"""Screen perception module: RapidOCR hand-card matching, semantic button locating, handoff & die-roll reading."""

from __future__ import annotations

import hashlib
import os
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from .shadow_sync import CARDS_BY_ID


def _norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Pre-index all 110 Twilight Struggle card titles for fast fuzzy OCR matching (both spaced & space-stripped)
_CARD_INDEX: list[tuple[int, str, str, str, set[str]]] = []
for _cid, _meta in sorted(CARDS_BY_ID.items()):
    _cname = str(_meta.get("name", ""))
    _cnorm = _norm_text(_cname)
    _cflat = _cnorm.replace(" ", "")
    _ctoks = {t for t in _cnorm.split() if len(t) >= 2}
    _CARD_INDEX.append((_cid, _cname, _cnorm, _cflat, _ctoks))


# Semantic button keywords rendered in Playdek's Steam Twilight Struggle UI
SEMANTIC_BUTTON_PATTERNS: dict[str, tuple[str, ...]] = {
    "handoff_continue": ("continue", "ready", "begin turn", "start turn", "ok", "proceed"),
    "confirm_done": ("done", "confirm", "finish", "end placement", "commit", "ok"),
    "play_mode_event": ("play event", "event", "trigger event"),
    "play_mode_ops_influence": ("operations", "use ops", "place influence", "conduct operations", "ops"),
    "play_mode_ops_coup": ("operations", "coup", "conduct operations", "ops"),
    "play_mode_ops_realign": ("operations", "realignment", "realign", "conduct operations", "ops"),
    "play_mode_space": ("space race", "space"),
    "play_mode_event_first": ("event first", "event then ops"),
    "play_mode_ops_first": ("ops first", "operations first", "ops then event"),
    "play_mode_discard": ("discard",),
    "op_mode_influence": ("place influence", "influence"),
    "op_mode_coup": ("coup", "coup attempt"),
    "op_mode_realign": ("realignment", "realign"),
    "roll_die": ("roll", "roll die", "roll dice"),
    "branch_0": ("yes", "accept", "allow", "play", "first", "us"),
    "branch_1": ("no", "decline", "cancel", "skip", "pass", "second", "ussr"),
}


@dataclass
class OCRBox:
    text: str
    score: float
    bbox_norm: list[float]  # [x0, y0, x1, y1] in full-window normalized coords
    center_norm: list[float]  # [cx, cy]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectedCard:
    card_id: int
    name: str
    match_score: float
    ocr_text: str
    click_norm: list[float]
    bbox_norm: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectedButton:
    semantic_key: str
    ocr_text: str
    score: float
    click_norm: list[float]
    bbox_norm: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DieRollReading:
    roller_die: int | None
    opp_die: int | None
    confidence: float
    raw_text: str
    needs_human_assist: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def match_card_title(raw_text: str, min_score: float = 0.68) -> tuple[int, str, float] | None:
    """Fuzzy-match an OCR string against all 110 canonical Deluxe Twilight Struggle cards.

    Handles condensed game fonts where OCR frequently drops inter-word spaces (e.g. 'MarshallPlan').
    """
    norm = _norm_text(raw_text)
    flat = norm.replace(" ", "")
    if len(flat) < 3:
        return None
    toks = {t for t in norm.split() if len(t) >= 2}

    best: tuple[int, str, float] | None = None
    best_score = 0.0
    for cid, cname, cnorm, cflat, ctoks in _CARD_INDEX:
        if norm == cnorm or flat == cflat:
            return cid, cname, 1.0
        # Strict geographic-region disambiguation for the 7 Scoring cards so truncated OCR lines like
        # "AMERICA SCORING" (from 2/3-line "SOUTH\nAMERICA\nSCORING") NEVER fuzzy-match "Africa Scoring" (#79)!
        if cid == 79 and "afr" not in flat:
            continue
        if cid == 2 and "eur" not in flat:
            continue
        if cid == 3 and not ("mid" in flat or "east" in flat):
            continue
        if cid == 38 and not ("southeast" in flat or "seasia" in flat or ("south" in flat and "asia" in flat)):
            continue
        if cid == 1 and ("southeast" in flat or "seasia" in flat or "asia" not in flat):
            continue
        if cid == 37 and ("south" in flat or "outh" in flat or ("cent" not in flat and "cnt" not in flat)):
            continue
        if cid == 81 and ("cent" in flat or ("south" not in flat and "outh" not in flat and not flat.startswith("samerica") and "souamerica" not in flat)):
            continue
        # Match-24 T4 AR1 regression: wrapped 'NUCLEAR\nTEST BAN' (#34) previously matched line 1 'NUCLEAR'
        # to #41 Nuclear Subs (score 0.879!), turning on phantom NUCLEAR_SUBS_ACTIVE -> DEFCON-1 suicide!
        # Similarly disambiguate wrapped 'LATIN AMERICAN\nDEATH SQUADS' (#69) vs 'DEBT CRISIS' (#95).
        if cid == 41 and "sub" not in flat:
            continue
        if cid == 34 and not ("test" in flat or "ban" in flat):
            continue
        if cid == 69 and not ("death" in flat or "squad" in flat):
            continue
        if cid == 95 and not ("debt" in flat or "cris" in flat):
            continue
        # Compare both spaced and space-stripped forms (critical for condensed card headers!)
        seq_spaced = SequenceMatcher(None, norm, cnorm).ratio()
        seq_flat = SequenceMatcher(None, flat, cflat).ratio()
        seq = max(seq_spaced, seq_flat)
        if len(flat) >= 5 and (flat in cflat or cflat in flat):
            sub_ratio = min(len(flat), len(cflat)) / max(len(flat), len(cflat))
            seq = max(seq, 0.72 + 0.25 * sub_ratio)
        if toks and ctoks and len(toks) > 1:
            jaccard = len(toks & ctoks) / len(toks | ctoks)
            score = max(seq_flat, 0.65 * seq + 0.35 * jaccard)
        else:
            score = seq
        if score > best_score:
            best_score = score
            best = (cid, cname, float(round(score, 4)))

    if best is not None and best[2] >= min_score:
        return best
    return None


def parse_die_rolls_from_text(lines: list[str], needs_two_dice: bool = False) -> DieRollReading:
    """Extract die roll face(s) 1..6 from OCR lines captured from Playdek's die banner or log."""
    joined = " | ".join(lines)
    low = joined.lower()

    if needs_two_dice:
        # Look for patterns like "US rolls 5 ... USSR rolls 3" or "US: 5 ... USSR: 2" or "5 vs 3"
        rolls = [int(m) for m in re.findall(r"(?:roll(?:s|ed)?\s*[:=]?\s*(?:a\s*)?|die\s*[:=]?\s*)([1-6])\b", low)]
        if len(rolls) >= 2:
            return DieRollReading(
                roller_die=rolls[-2],
                opp_die=rolls[-1],
                confidence=0.90,
                raw_text=joined,
                needs_human_assist=False,
            )
        m_us = re.search(r"\b(?:us|usa)\s*(?:roll)?\s*[:=]\s*([1-6])\b", low)
        m_su = re.search(r"\b(?:ussr|soviet)\s*(?:roll)?\s*[:=]\s*([1-6])\b", low)
        if m_us and m_su:
            return DieRollReading(
                roller_die=int(m_us.group(1)),
                opp_die=int(m_su.group(1)),
                confidence=0.88,
                raw_text=joined,
                needs_human_assist=False,
            )
        m_vs = re.search(r"\b([1-6])\s*(?:vs\.?|to|-|/)\s*([1-6])\b", low)
        if m_vs:
            return DieRollReading(
                roller_die=int(m_vs.group(1)),
                opp_die=int(m_vs.group(2)),
                confidence=0.80,
                raw_text=joined,
                needs_human_assist=False,
            )
        return DieRollReading(
            roller_die=None,
            opp_die=None,
            confidence=0.0,
            raw_text=joined,
            needs_human_assist=True,
        )

    # Single die roll (Coup / Space / War / Trap) — also handles Playdek Game Log "SUCCESS:1[+4-2x2=1]" and "Dieroll:1--Success!"
    m_gl = re.search(r"(?:success|fail(?:ed|ure)?|defeat|victory)\s*:\s*([1-6])(?:\s*[\[\(]|\b)", low)
    if m_gl:
        return DieRollReading(
            roller_die=int(m_gl.group(1)),
            opp_die=0,
            confidence=0.95,
            raw_text=joined,
            needs_human_assist=False,
        )
    # Negative lookahead (?!\s*[-–]\s*\d) prevents matching range rules like "Roll 1-3" while allowing "Dieroll:1--Success!"
    rolls = [int(m) for m in re.findall(r"(?:roll(?:s|ed)?\s*[:=]?\s*(?:a\s*)?|die\s*[:=]?\s*|result\s*[:=]?\s*)([1-6])(?!\s*[-–]\s*\d)\b", low)]
    if rolls:
        return DieRollReading(
            roller_die=rolls[-1],
            opp_die=0,
            confidence=0.90,
            raw_text=joined,
            needs_human_assist=False,
        )

    # Check if there is an isolated standalone single digit 1..6 box in the die popup
    solo_digits = [int(ln.strip()) for ln in lines if re.fullmatch(r"[1-6]", ln.strip())]
    if len(solo_digits) == 1:
        return DieRollReading(
            roller_die=solo_digits[0],
            opp_die=0,
            confidence=0.72,
            raw_text=joined,
            needs_human_assist=True,  # Flag assist when only a bare digit was seen without "roll" text
        )

    return DieRollReading(
        roller_die=None,
        opp_die=None,
        confidence=0.0,
        raw_text=joined,
        needs_human_assist=True,
    )


_SHARED_RAPID_OCR: Any = None


class ScreenPerceptor:
    """RapidOCR-backed screen perception for Twilight Struggle Pass & Play."""

    def __init__(self, min_card_score: float = 0.68, min_button_score: float = 0.72):
        self.min_card_score = float(min_card_score)
        self.min_button_score = float(min_button_score)
        self._ocr: Any = None
        self._roi_cache: OrderedDict[tuple[Any, ...], list[Any]] = OrderedDict()
        self._roi_slot_cache: OrderedDict[tuple[Any, ...], tuple[np.ndarray, list[Any]]] = OrderedDict()

    @staticmethod
    def _sub_nearly_identical(sub_a: np.ndarray, sub_b: np.ndarray) -> bool:
        """Return True iff two subsampled uint8 ROI patches differ only by tiny JPEG/DirectX jitter.

        Rejects any real text/digit change (where high-contrast glyph pixels jump by >=80 across >=10 pixels)
        while hitting cache on static HUD/top-bar/bottom-log crops across consecutive `/api/raw_frame.jpg` captures.
        """
        if sub_a.shape != sub_b.shape or sub_a.size == 0:
            return False
        adiff = np.abs(sub_a.astype(np.int16) - sub_b.astype(np.int16))
        return float(adiff.mean()) <= 2.0 and int((adiff >= 28).sum()) <= 2

    def _get_ocr(self) -> Any:
        global _SHARED_RAPID_OCR
        if self._ocr is None:
            if _SHARED_RAPID_OCR is not None:
                self._ocr = _SHARED_RAPID_OCR
                return self._ocr
            from rapidocr_onnxruntime import RapidOCR

            n_thr = min(6, max(4, (os.cpu_count() or 4)))
            gpu_kwargs: dict[str, Any] = {}
            try:
                import onnxruntime as ort

                provs = set(ort.get_available_providers())
                if "DmlExecutionProvider" in provs:
                    gpu_kwargs = {"det_use_dml": True, "rec_use_dml": True}
                elif "CUDAExecutionProvider" in provs:
                    gpu_kwargs = {"det_use_cuda": True, "rec_use_cuda": True}
            except Exception:
                pass
            for kwargs in (
                {**gpu_kwargs, "intra_op_num_threads": n_thr, "inter_op_num_threads": 1, "use_cls": False},
                {"intra_op_num_threads": n_thr, "inter_op_num_threads": 1, "use_cls": False},
                {"intra_op_num_threads": n_thr, "inter_op_num_threads": 1},
                {},
            ):
                try:
                    self._ocr = RapidOCR(**kwargs)
                    _SHARED_RAPID_OCR = self._ocr
                    break
                except Exception:
                    continue
        return self._ocr

    def ocr_crop_cached(self, crop_bgr: np.ndarray, tag: str = "") -> list[Any]:
        """Run RapidOCR (`use_cls=False`) on a preprocessed crop with exact + JPEG-tolerant caching (<0.1ms on hit)."""
        if crop_bgr is None or crop_bgr.size == 0:
            return []
        ch, cw = crop_bgr.shape[:2]
        sub = np.ascontiguousarray(crop_bgr[::2, ::2])
        crop_sig = hashlib.blake2b(sub.tobytes(), digest_size=8).digest()
        cache_key = ("crop", tag, cw, ch, crop_sig)
        cached = self._roi_cache.get(cache_key)
        if cached is not None:
            self._roi_cache.move_to_end(cache_key)
            return list(cached)
        slot_key = ("crop", tag, cw, ch)
        prev_slot = self._roi_slot_cache.get(slot_key)
        if prev_slot is not None and self._sub_nearly_identical(sub, prev_slot[0]):
            self._roi_slot_cache.move_to_end(slot_key)
            return list(prev_slot[1])
        ocr = self._get_ocr()
        try:
            result, _ = ocr(crop_bgr, use_cls=False)
        except TypeError:
            result, _ = ocr(crop_bgr)
        out = list(result) if result else []
        self._roi_cache[cache_key] = list(out)
        if len(self._roi_cache) > 128:
            self._roi_cache.popitem(last=False)
        self._roi_slot_cache[slot_key] = (sub.copy(), list(out))
        if len(self._roi_slot_cache) > 64:
            self._roi_slot_cache.popitem(last=False)
        return out

    def ocr_roi(self, frame_bgr: np.ndarray, roi: list[float] | tuple[float, float, float, float]) -> list[OCRBox]:
        """Run RapidOCR on a normalized ROI and return boxes mapped back to full-window [0, 1] coords."""
        h, w = frame_bgr.shape[:2]
        x0 = max(0, min(w - 1, int(round(roi[0] * w))))
        y0 = max(0, min(h - 1, int(round(roi[1] * h))))
        x1 = max(x0 + 1, min(w, int(round(roi[2] * w))))
        y1 = max(y0 + 1, min(h, int(round(roi[3] * h))))
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return []

        # Fast exact + JPEG-tolerant ROI cache (<0.1ms): eliminates duplicate DirectML/CPU OCR calls
        # on unchanged HUD/top-bar/hand/log regions across consecutive `/api/raw_frame.jpg` captures.
        sub = np.ascontiguousarray(crop[::2, ::2])
        crop_sig = hashlib.blake2b(sub.tobytes(), digest_size=8).digest()
        cache_key = (w, h, (x0, y0, x1, y1), crop_sig)
        cached = self._roi_cache.get(cache_key)
        if cached is not None:
            self._roi_cache.move_to_end(cache_key)
            return list(cached)
        slot_key = ("roi", w, h, (x0, y0, x1, y1))
        prev_slot = self._roi_slot_cache.get(slot_key)
        if prev_slot is not None and self._sub_nearly_identical(sub, prev_slot[0]):
            self._roi_slot_cache.move_to_end(slot_key)
            return list(prev_slot[1])

        ocr = self._get_ocr()
        try:
            result, _ = ocr(crop, use_cls=False)
        except TypeError:
            result, _ = ocr(crop)
        boxes: list[OCRBox] = []
        if not result:
            self._roi_cache[cache_key] = []
            if len(self._roi_cache) > 128:
                self._roi_cache.popitem(last=False)
            self._roi_slot_cache[slot_key] = (sub.copy(), [])
            if len(self._roi_slot_cache) > 64:
                self._roi_slot_cache.popitem(last=False)
            return boxes

        for item in result:
            pts, text, conf = item[0], str(item[1]), float(item[2])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bx0 = (x0 + min(xs)) / max(w, 1)
            by0 = (y0 + min(ys)) / max(h, 1)
            bx1 = (x0 + max(xs)) / max(w, 1)
            by1 = (y0 + max(ys)) / max(h, 1)
            boxes.append(
                OCRBox(
                    text=text,
                    score=round(conf, 4),
                    bbox_norm=[round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4)],
                    center_norm=[round(0.5 * (bx0 + bx1), 4), round(0.5 * (by0 + by1), 4)],
                )
            )
        self._roi_cache[cache_key] = list(boxes)
        if len(self._roi_cache) > 128:
            self._roi_cache.popitem(last=False)
        self._roi_slot_cache[slot_key] = (sub.copy(), list(boxes))
        if len(self._roi_slot_cache) > 64:
            self._roi_slot_cache.popitem(last=False)
        return boxes

    def detect_hand_cards(
        self,
        frame_bgr: np.ndarray,
        hand_roi: list[float],
    ) -> list[DetectedCard]:
        """Detect cards visible in the active player's hand tray, deduplicating multi-line titles."""
        boxes = self.ocr_roi(frame_bgr, hand_roi)
        # Try single OCR lines AND adjacent vertical pairs (two-line card titles like "Middle East\nScoring")
        candidates: list[tuple[str, float, list[float]]] = []
        for b in boxes:
            candidates.append((b.text, b.score, b.bbox_norm))

        # Merge horizontally aligned vertical neighbors (2-line and 3-line card titles like
        # "SOUTH\nAMERICA\nSCORING", "CENTRAL\nAMERICA\nSCORING", "MIDDLE EAST\nSCORING")
        pairs: list[tuple[int, int]] = []
        for i, a in enumerate(boxes):
            for j, b in enumerate(boxes):
                if i == j:
                    continue
                if abs(a.center_norm[0] - b.center_norm[0]) < 0.06 and 0.0 < (b.center_norm[1] - a.center_norm[1]) < 0.045:
                    pairs.append((i, j))
                    merged_text = f"{a.text} {b.text}"
                    merged_bbox = [
                        min(a.bbox_norm[0], b.bbox_norm[0]),
                        min(a.bbox_norm[1], b.bbox_norm[1]),
                        max(a.bbox_norm[2], b.bbox_norm[2]),
                        max(a.bbox_norm[3], b.bbox_norm[3]),
                    ]
                    candidates.append((merged_text, min(a.score, b.score), merged_bbox))
        for i, j in pairs:
            a, b = boxes[i], boxes[j]
            for k, c in enumerate(boxes):
                if k in (i, j):
                    continue
                if abs(b.center_norm[0] - c.center_norm[0]) < 0.06 and 0.0 < (c.center_norm[1] - b.center_norm[1]) < 0.045:
                    merged_text = f"{a.text} {b.text} {c.text}"
                    merged_bbox = [
                        min(a.bbox_norm[0], b.bbox_norm[0], c.bbox_norm[0]),
                        min(a.bbox_norm[1], b.bbox_norm[1], c.bbox_norm[1]),
                        max(a.bbox_norm[2], b.bbox_norm[2], c.bbox_norm[2]),
                        max(a.bbox_norm[3], b.bbox_norm[3], c.bbox_norm[3]),
                    ]
                    candidates.append((merged_text, min(a.score, b.score, c.score), merged_bbox))

        slot_candidates: list[tuple[int, DetectedCard]] = []
        for text, ocr_conf, bbox in candidates:
            m = match_card_title(text, min_score=self.min_card_score)
            if m is None:
                continue
            cid, cname, mscore = m
            combined = round(0.75 * mscore + 0.25 * ocr_conf, 4)
            click_xy = [
                round(0.5 * (bbox[0] + bbox[2]), 4),
                round(min(0.97, bbox[3] + 0.045), 4),  # Click card body slightly below title bar
            ]
            det = DetectedCard(
                card_id=cid,
                name=cname,
                match_score=combined,
                ocr_text=text,
                click_norm=click_xy,
                bbox_norm=bbox,
            )
            clean_len = len(re.sub(r"[^a-z0-9]", "", text.lower()))
            slot_candidates.append((clean_len, det))

        # Resolve physical horizontal card slots FIRST (|dx| < 0.04) before deduplicating by card_id.
        # Otherwise a 2-line suffix of a 3-line card (e.g. "THE CHINA CARD*" inside "NIXON PLAYS
        # THE CHINA CARD*") can both tie/beat the full 3-line title at that slot AND overwrite the
        # real "THE CHINA CARD" sitting in another slot with slightly lower OCR confidence!
        # Within a slot, prefer candidates within 0.03 of the top score that cover more OCR text.
        slots: list[list[tuple[int, DetectedCard]]] = []
        for item in sorted(slot_candidates, key=lambda x: x[1].click_norm[0]):
            cx = item[1].click_norm[0]
            placed = False
            for grp in slots:
                grp_cx = sum(g[1].click_norm[0] for g in grp) / len(grp)
                if abs(cx - grp_cx) < 0.04:
                    grp.append(item)
                    placed = True
                    break
            if not placed:
                slots.append([item])

        best_by_cid: dict[int, DetectedCard] = {}
        for grp in slots:
            top_score = max(d.match_score for _, d in grp)
            near_top = [(clen, d) for clen, d in grp if d.match_score >= top_score - 0.03]
            _, winner = max(near_top, key=lambda x: (x[0], x[1].match_score))
            cid = winner.card_id
            if cid not in best_by_cid or winner.match_score > best_by_cid[cid].match_score:
                best_by_cid[cid] = winner

        return sorted(best_by_cid.values(), key=lambda c: c.click_norm[0])

    def detect_buttons(
        self,
        frame_bgr: np.ndarray,
        roi: list[float],
        semantic_keys: list[str] | None = None,
    ) -> dict[str, DetectedButton]:
        """Locate semantic UI buttons by their rendered OCR label inside `roi`."""
        boxes = self.ocr_roi(frame_bgr, roi)
        keys = semantic_keys or list(SEMANTIC_BUTTON_PATTERNS.keys())
        found: dict[str, DetectedButton] = {}
        for b in boxes:
            norm = _norm_text(b.text)
            flat = norm.replace(" ", "")
            if not flat:
                continue
            for key in keys:
                pats = SEMANTIC_BUTTON_PATTERNS.get(key, ())
                for pat in pats:
                    pflat = pat.replace(" ", "")
                    if pat == norm or flat == pflat or pat in norm or (len(pflat) >= 4 and pflat in flat):
                        score = round(0.85 * b.score + 0.15, 4)
                    else:
                        seq = max(SequenceMatcher(None, norm, pat).ratio(), SequenceMatcher(None, flat, pflat).ratio())
                        score = round(seq * b.score, 4)
                    if score >= self.min_button_score:
                        if key not in found or score > found[key].score:
                            found[key] = DetectedButton(
                                semantic_key=key,
                                ocr_text=b.text,
                                score=score,
                                click_norm=b.center_norm,
                                bbox_norm=b.bbox_norm,
                            )
        return found

    def detect_handoff(
        self,
        frame_bgr: np.ndarray,
        handoff_roi: list[float],
    ) -> dict[str, Any]:
        """Detect Pass & Play player-handoff curtain ('Pass to US/USSR' / 'Continue')."""
        boxes = self.ocr_roi(frame_bgr, handoff_roi)
        joined = " ".join(b.text for b in boxes)
        low = joined.lower()
        low_flat = re.sub(r"\s+", "", low)
        side: str | None = None
        if "ussr" in low_flat or "soviet" in low_flat:
            side = "USSR"
        elif re.search(r"\b(us|usa|united states)\b", low) or "unitedstates" in low_flat:
            side = "US"

        has_handoff_kw = any(k in low_flat for k in ("pass", "yourturn", "continue", "ready", "begin", "player"))
        continue_btn: DetectedButton | None = None
        for b in boxes:
            bn = _norm_text(b.text).replace(" ", "")
            if any(k in bn for k in ("continue", "ready", "ok", "begin", "start")):
                continue_btn = DetectedButton(
                    semantic_key="handoff_continue",
                    ocr_text=b.text,
                    score=b.score,
                    click_norm=b.center_norm,
                    bbox_norm=b.bbox_norm,
                )
                break

        return {
            "is_handoff": bool(has_handoff_kw and (continue_btn is not None or side is not None)),
            "prompted_side": side,
            "continue_button": continue_btn.to_dict() if continue_btn else None,
            "raw_text": joined,
        }

    def detect_die_rolls(
        self,
        frame_bgr: np.ndarray,
        die_log_roi: list[float],
        needs_two_dice: bool = False,
    ) -> DieRollReading:
        boxes = self.ocr_roi(frame_bgr, die_log_roi)
        lines = [b.text for b in boxes]
        return parse_die_rolls_from_text(lines, needs_two_dice=needs_two_dice)
