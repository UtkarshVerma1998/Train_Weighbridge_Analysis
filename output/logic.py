"""
logic.py — Real-Time Train Weighbridge Analysis
Processes the weighbridge CSV row-by-row and outputs wagon_number + weight pairs.

Usage:
    python logic.py assignment_wagon_data.csv output.csv
"""

import csv
import sys
from collections import Counter


# --- Tuned parameters (discovered from data analysis) ---
DEBOUNCE_THRESHOLD = 6
AXLES_PER_WAGON = 4
STABILITY_HOLD = 15
PREFIX_CONFIRM_RATIO = 0.70
TIE_READ_MULTIPLIER = 2.0
RAKE_DEFAULT_PREFIX = '224422'


def compute_check_digit(first_ten_digits):
    """Indian Railway RDSO check digit algorithm."""
    digits = [int(ch) for ch in first_ten_digits]
    odd_sum = digits[1] + digits[3] + digits[5] + digits[7] + digits[9]
    even_sum = digits[0] + digits[2] + digits[4] + digits[6] + digits[8]
    return (10 - (3 * odd_sum + even_sum) % 10) % 10


def is_valid_wagon_number(number):
    """Check if an 11-digit wagon number passes the RDSO check digit."""
    if len(number) != 11 or not number.isdigit():
        return False
    expected = compute_check_digit(number[:10])
    return int(number[10]) == expected


class SignalDebouncer:
    """
    Filters noisy classifier output by requiring N consecutive
    agreeing frames before confirming a state change.
    """
    def __init__(self, threshold, allowed_states=None):
        self.threshold = threshold
        self.allowed_states = allowed_states
        self.confirmed_state = None
        self.pending_state = None
        self.pending_count = 0

    def update(self, raw_value):
        """Feed one frame. Returns (current_state, did_transition)."""
        if self.allowed_states and raw_value not in self.allowed_states:
            return self.confirmed_state, False

        transitioned = False

        if raw_value == self.confirmed_state:
            # Same as current — reset any pending candidate
            self.pending_state = None
            self.pending_count = 0

        elif raw_value == self.pending_state:
            # Candidate streak continues
            self.pending_count += 1
            if self.pending_count >= self.threshold:
                self.confirmed_state = self.pending_state
                self.pending_state = None
                self.pending_count = 0
                transitioned = True
        else:
            # New candidate
            self.pending_state = raw_value
            self.pending_count = 1

        return self.confirmed_state, transitioned


class WagonBoundaryDetector:
    """
    Detects when a wagon enters or exits the camera view,
    using debounced wagon_event from both side cameras.
    Camera 1 drives boundary decisions; camera 2 runs independently.
    """
    def __init__(self):
        wagon_states = {'single_wagon', 'wagon_switch', 'no_wagon'}
        self.camera1 = SignalDebouncer(DEBOUNCE_THRESHOLD, wagon_states)
        self.camera2 = SignalDebouncer(DEBOUNCE_THRESHOLD, wagon_states)
        self.previous_state = None

    def update(self, event_cam1, event_cam2):
        """Returns 'ENTERED', 'EXITED', or None."""
        current_state, changed = self.camera1.update(event_cam1)
        self.camera2.update(event_cam2)  # track but don't use for decisions

        if not changed:
            return None

        old = self.previous_state
        self.previous_state = current_state

        # Wagon just left the view
        if old == 'single_wagon' and current_state in ('wagon_switch', 'no_wagon'):
            return 'EXITED'

        # New wagon just appeared
        if old in ('wagon_switch', 'no_wagon', None) and current_state == 'single_wagon':
            return 'ENTERED'

        return None


class WeighCycleTracker:
    """
    Tracks the scale's weighing---/weighing_over oscillation.
    Registers a weight after every 4th cycle (one per axle-pair).
    Also maintains a stability fallback for the guard van.
    """
    def __init__(self):
        self.last_valid_status = None
        self.cycle_count = 0
        self.current_display = None
        self.hold_count = 0
        self.last_registered_weight = None
        self.last_stable_weight = None

    def update(self, raw_status, raw_weight):
        """Feed one frame. Returns the registered weight, or None."""
        registered = None
        status = str(raw_status).strip()
        weight = self._parse_weight(raw_weight)

        # Count cycles using last-valid-state model
        # (ignore 'others', 'weighing_in', nulls — only track real states)
        if status in ('weighing---', 'weighing_over'):
            if (self.last_valid_status is not None
                    and status != self.last_valid_status
                    and self.last_valid_status == 'weighing---'):
                self.cycle_count += 1
                if self.cycle_count % AXLES_PER_WAGON == 0:
                    if weight is not None and weight > 0:
                        registered = weight
                        self.last_registered_weight = weight
            self.last_valid_status = status

        # Track display stability (fallback for guard van)
        if weight is not None and weight > 0:
            if weight == self.current_display:
                self.hold_count += 1
            else:
                self.current_display = weight
                self.hold_count = 1

            if self.hold_count == STABILITY_HOLD:
                self.last_stable_weight = weight

        return registered

    def get_fallback_weight(self):
        """Returns stable weight if it differs from last registered (guard van case)."""
        if self.last_stable_weight and self.last_stable_weight != self.last_registered_weight:
            return self.last_stable_weight
        return None

    @staticmethod
    def _parse_weight(value):
        try:
            w = float(value)
            if w != w:  # NaN check
                return None
            return w
        except (ValueError, TypeError):
            return None


def clean_ocr_readings(raw_readings):
    """Strip noise from raw OCR strings. Keep only numeric reads with 3+ digits."""
    cleaned = []
    for reading in raw_readings:
        text = str(reading).strip()
        if text in ('', 'nan', 'None'):
            continue
        # Handle scientific notation from Excel (e.g., "8.60411E+11")
        if '.' in text:
            text = text.split('.')[0]
        if text.isdigit() and len(text) >= 3:
            cleaned.append(text)
    return cleaned


def resolve_wagon_number(cam1_raw, cam2_raw):
    """
    Resolve the best wagon number from accumulated OCR readings.

    Strategy:
      SUFFIX (last 5): from the camera with more consistent suffix reads
      PREFIX (first 6): 224422 if confirmed by either camera at >=70%,
                        else the consistent camera's most common prefix
    """
    cam1 = clean_ocr_readings(cam1_raw)
    cam2 = clean_ocr_readings(cam2_raw)

    if not cam1 and not cam2:
        return None, {}

    # Keep only full 11-digit reads for structured analysis
    full_cam1 = [r for r in cam1 if len(r) == 11]
    full_cam2 = [r for r in cam2 if len(r) == 11]

    # ---- STEP 1: Resolve SUFFIX (last 5 digits) ----
    suffix, reliable_reads, chosen_side = _pick_suffix(full_cam1, full_cam2, cam1, cam2)
    if suffix is None:
        return None, {}

    # ---- STEP 2: Resolve PREFIX (first 6 digits) ----
    prefix, method = _pick_prefix(full_cam1, full_cam2, reliable_reads)

    wagon_number = prefix + suffix
    info = {
        'prefix': prefix,
        'suffix': suffix,
        'method': method,
        'side': chosen_side,
        'cam1_reads': len(full_cam1),
        'cam2_reads': len(full_cam2),
    }
    return wagon_number, info


def _pick_suffix(full_cam1, full_cam2, all_cam1, all_cam2):
    """Find the best last-5 digits using camera consistency comparison."""

    suffixes_cam1 = Counter([r[6:] for r in full_cam1])
    suffixes_cam2 = Counter([r[6:] for r in full_cam2])

    top_cam1 = suffixes_cam1.most_common(1)[0] if suffixes_cam1 else ('?', 0)
    top_cam2 = suffixes_cam2.most_common(1)[0] if suffixes_cam2 else ('?', 0)

    consistency_cam1 = top_cam1[1] / len(full_cam1) if full_cam1 else 0
    consistency_cam2 = top_cam2[1] / len(full_cam2) if full_cam2 else 0

    # Pick the more consistent side
    if consistency_cam1 > consistency_cam2:
        return top_cam1[0], full_cam1, 'CAM1'

    if consistency_cam2 > consistency_cam1:
        return top_cam2[0], full_cam2, 'CAM2'

    # TIE: prefer the camera with significantly more data
    if len(full_cam2) > TIE_READ_MULTIPLIER * len(full_cam1) and full_cam2:
        return top_cam2[0], full_cam2, 'CAM2'

    if len(full_cam1) > TIE_READ_MULTIPLIER * len(full_cam2) and full_cam1:
        return top_cam1[0], full_cam1, 'CAM1'

    # Still tied: use prefix consistency as final tiebreaker
    prefix_consistency_1 = _top_fraction([r[:6] for r in full_cam1])
    prefix_consistency_2 = _top_fraction([r[:6] for r in full_cam2])

    if prefix_consistency_1 >= prefix_consistency_2 and full_cam1:
        return top_cam1[0], full_cam1, 'CAM1'
    if full_cam2:
        return top_cam2[0], full_cam2, 'CAM2'

    # No 11-digit reads at all — try partial reads
    partials = [r for r in all_cam1 + all_cam2 if len(r) >= 5]
    if partials:
        best_partial = Counter([r[-5:] for r in partials]).most_common(1)[0][0]
        return best_partial, [], 'PARTIAL'

    return None, [], 'NONE'


def _pick_prefix(full_cam1, full_cam2, reliable_reads):
    """Determine the prefix using layered decision rules."""

    # Rule 1: Does either camera strongly confirm 224422?
    frac_cam1 = _count_prefix(full_cam1, RAKE_DEFAULT_PREFIX) / len(full_cam1) if full_cam1 else 0
    frac_cam2 = _count_prefix(full_cam2, RAKE_DEFAULT_PREFIX) / len(full_cam2) if full_cam2 else 0

    if frac_cam1 >= PREFIX_CONFIRM_RATIO or frac_cam2 >= PREFIX_CONFIRM_RATIO:
        return RAKE_DEFAULT_PREFIX, 'DEFAULT'

    # Rule 2: Guard van detection (860411 dominates)
    combined = full_cam1 + full_cam2
    if combined:
        guard_fraction = _count_prefix(combined, '860411') / len(combined)
        if guard_fraction > 0.5:
            return '860411', 'GUARD_VAN'

    # Rule 3: Different allotment — consistent camera shows a valid 22__22 prefix
    if reliable_reads:
        camera_prefix = Counter([r[:6] for r in reliable_reads]).most_common(1)[0][0]

        is_valid_allotment = (
            len(camera_prefix) == 6
            and camera_prefix[:2] == '22'
            and camera_prefix[4:6] == '22'
            and camera_prefix != RAKE_DEFAULT_PREFIX
        )

        if is_valid_allotment:
            return camera_prefix, 'DIFF_ALLOTMENT'

        if camera_prefix == RAKE_DEFAULT_PREFIX:
            return RAKE_DEFAULT_PREFIX, 'DEFAULT'

    # Rule 4: Fallback — garbled prefix, use rake default
    return RAKE_DEFAULT_PREFIX, 'DEFAULT'


def _top_fraction(values):
    """What fraction of values equals the most common value?"""
    if not values:
        return 0
    top_count = Counter(values).most_common(1)[0][1]
    return top_count / len(values)


def _count_prefix(reads, target_prefix):
    """Count how many reads start with the target prefix."""
    return sum(1 for r in reads if r[:6] == target_prefix)


class WeighbridgeProcessor:
    """
    Top-level state machine. Processes one CSV row at a time.
    Maintains OCR buffers per wagon and pairs resolved numbers
    with registered weights via a FIFO queue.
    """
    def __init__(self):
        self.boundary_detector = WagonBoundaryDetector()
        self.weight_tracker = WeighCycleTracker()

        self.cam1_buffer = []
        self.cam2_buffer = []
        self.wagon_on_scale = False
        self.seen_first_ocr = False
        self.end_of_train_handled = False

        self.pending_numbers = []
        self.pending_weights = []
        self.results = []
        self.wagon_info = []
        self.row_count = 0

    def process_row(self, row):
        """Feed one CSV row into the state machine."""
        self.row_count += 1

        event_cam1 = row.get('wagon_event', '').strip()
        event_cam2 = row.get('wagon_event_secondary', '').strip()
        weight_status = row.get('weight_status', '').strip()
        weight_value = row.get('weight', '')
        ocr_cam1 = row.get('ocr_detection_side1', '').strip()
        ocr_cam2 = row.get('ocr_detection_side2', '').strip()

        # 1) Detect wagon boundaries
        boundary_event = self.boundary_detector.update(event_cam1, event_cam2)

        if boundary_event == 'EXITED':
            self._finalize_current_wagon()
        elif boundary_event == 'ENTERED':
            self.wagon_on_scale = True
            self.cam1_buffer = []
            self.cam2_buffer = []

        # 2) Accumulate OCR while wagon is in view
        if self.wagon_on_scale:
            if ocr_cam1 and ocr_cam1 not in ('', 'nan', 'None'):
                self.cam1_buffer.append(ocr_cam1)
            if ocr_cam2 and ocr_cam2 not in ('', 'nan', 'None'):
                self.cam2_buffer.append(ocr_cam2)

        # 3) Track weight cycles
        registered_weight = self.weight_tracker.update(weight_status, weight_value)
        if registered_weight is not None:
            self.pending_weights.append(registered_weight)
            self._try_pair()

        # 4) Handle end-of-train
        if weight_status == 'end_of_train':
            self._handle_end_of_train()

    def _finalize_current_wagon(self):
        """Wagon exited camera view — resolve its OCR and queue the number."""
        self.wagon_on_scale = False

        wagon_number, info = resolve_wagon_number(self.cam1_buffer, self.cam2_buffer)
        self.cam1_buffer = []
        self.cam2_buffer = []

        if wagon_number is not None:
            self.seen_first_ocr = True
            self.pending_numbers.append(wagon_number)
            self.wagon_info.append(info)
            self._try_pair()
        elif not self.seen_first_ocr:
            # Engine segments — no OCR, no output
            self.wagon_info.append({'method': 'ENGINE'})

    def _try_pair(self):
        """FIFO: pair pending numbers with pending weights."""
        while self.pending_numbers and self.pending_weights:
            number = self.pending_numbers.pop(0)
            weight = self.pending_weights.pop(0)
            self.results.append((number, weight))

    def _handle_end_of_train(self):
        """Flush remaining buffers and apply stability fallback for guard van."""
        if self.end_of_train_handled:
            return
        self.end_of_train_handled = True

        # Finalize any wagon still in buffer
        if self.cam1_buffer or self.cam2_buffer:
            self._finalize_current_wagon()

        # Guard van might not get a 4-cycle weight — use stability fallback
        fallback = self.weight_tracker.get_fallback_weight()
        if fallback and self.pending_numbers:
            self.pending_weights.append(fallback)
            self._try_pair()

    def finalize(self):
        """Call after all rows are processed."""
        if self.cam1_buffer or self.cam2_buffer:
            self._finalize_current_wagon()

        fallback = self.weight_tracker.get_fallback_weight()
        if fallback and self.pending_numbers:
            self.pending_weights.append(fallback)
            self._try_pair()

        return self.results


def main(input_path, output_path):
    processor = WeighbridgeProcessor()

    with open(input_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            processor.process_row(row)

    results = processor.finalize()

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['wagon_number', 'weight'])
        for wagon_number, weight in results:
            writer.writerow([wagon_number, weight])

    print(f'{len(results)} wagon-weight pairs written to {output_path}')


if __name__ == '__main__':
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'assignment_wagon_data.csv'
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'output.csv'
    main(input_file, output_file)
