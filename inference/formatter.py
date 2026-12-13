def print_inference_summary(res: dict, verbose: bool = False) -> None:
    """Formats and prints binary Fall / Non-Fall prediction results."""
    if "error" in res:
        print(f"Error processing file: {res['error']}")
        return

    print("\n" + "=" * 60)
    print(" CSI FALL DETECTION SYSTEM SUMMARY")
    print("=" * 60)
    print(f" File Name        : {res['file_name']}")
    print(
        f" Total Duration   : {res['total_frames']} frames ({res['total_windows']} windows)"
    )
    print("-" * 60)
    print(f" FINAL PREDICTION : >> {res['final_prediction']} <<")
    print(f" Confidence       : {res['overall_confidence'] * 100:.2f}%")
    print("-" * 60)

    fall_bar = "█" * int(res["fall_prob"] * 20)
    non_fall_bar = "█" * int(res["non_fall_prob"] * 20)

    print(" Binary Probabilities:")
    print(f"   - Fall        : {res['fall_prob']*100:6.2f}% | {fall_bar}")
    print(f"   - Non-Fall    : {res['non_fall_prob']*100:6.2f}% | {non_fall_bar}")
    print("=" * 60)

    if verbose:
        print("\nDetailed Window Logs:")
        print("-" * 60)
        for w in res["window_results"]:
            status = "FALL" if w["is_fall"] else "NON-FALL"
            print(
                f"Window {w['window_index']:02d} (Frames {w['start_frame']:03d}-{w['end_frame']:03d}) | "
                f"Status: {status:<8} | Fall Probability: {w['fall_prob']*100:.2f}%"
            )