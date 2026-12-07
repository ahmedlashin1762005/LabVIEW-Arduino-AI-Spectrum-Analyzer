def format_visa_command(wave_type, freq, amp, offset):
    """
    Receives 4 inputs from LabVIEW, clamps voltage to Arduino safe range (0-5V),
    and returns a formatted string command ending with newline for VISA Write.
    """
    w_type = int(wave_type)
    if w_type not in (0, 1, 2, 3):
        w_type = 0

    f = max(0.5, min(float(freq), 100.0))
    off = max(0.0, min(float(offset), 5.0))

    # Ensure offset + amp <= 5.0 and offset - amp >= 0.0
    max_amp = min(off, 5.0 - off)
    a = max(0.0, min(float(amp), max_amp))

    return f"{w_type},{f:.2f},{a:.2f},{off:.2f}\n"