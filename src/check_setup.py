"""Check that everything the interface needs is in place.

Usage:   python -m src.check_setup            (quick check, a few seconds)
         python -m src.check_setup --full     (also asks one real question end to end)
"""
import argparse
import sys

from .quran_qa_engine import ensure_utf8_console, get_engine


def main(argv=None):
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description="Check the Quran QA setup.")
    parser.add_argument("--full", action="store_true", help="also run one real question through the whole pipeline")
    args = parser.parse_args(argv)
    engine = get_engine()

    status = engine.get_system_status()
    print("\nQuran QA setup check\n" + "-" * 40)
    for check in status["checks"]:
        print(f"[{'OK' if check['ok'] else '!!'}] {check['label']}: {check['detail']}")
        if not check["ok"]:
            for step in check["fix"]:
                print("      to fix: " + step.replace("`", ""))
    if not status["ready"]:
        print("\nNot ready yet. Fix the items marked !! and run this check again.")
        return 1

    if args.full:
        print("\nAsking a real question (the first run loads the models and can take a few minutes) ...")
        result = engine.answer("What does the Quran say about patience?", log=False,
                               on_stage=lambda f, text: print(f"  {int(f * 100):>3}%  {text}"))
        if result["status"] == "error":
            print("[!!] The test question failed:", result["message"])
            for step in result["fix"]:
                print("      to fix: " + step.replace("`", ""))
            return 1
        print(f"[OK] Test question finished in {result['elapsed_seconds']} s with status '{result['status']}'.")
        if result["status"] == "answered":
            print("     Cited verses:", ", ".join(c["verse_id"] for c in result["citations"]))
    print("\nEverything needed is in place. Start the interface with: python app/gradio_app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
