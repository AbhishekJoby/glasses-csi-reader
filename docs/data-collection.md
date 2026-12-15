# Guided CSI data collection

Run the guided collector from the repository root:

```powershell
python -m collection.session --replay .\samples\esp32s3_raw.log --out .\capture.h5 --person P01 --env E01 --sender-position "shelf, 1.2 m" --receiver-position "desk, 1.2 m" --trials sit stand walk
```

For a live ESP32 receiver, replace `--replay LOG` with `--port COM5` (and optionally `--baud 921600`). Omit person, environment, positions, notes, or trials to enter them interactively. Person identifiers must be codes such as `P01`; never enter a participant's name. Trial keys are `fall-forward`, `fall-backward`, `fall-sideways`, `sit`, `stand`, `walk`, `pick-up-object`, `lie-down`, and `empty-room`.

The collector creates three new files beside the requested HDF5 path: the recording, `<name>.events.json`, and `<name>.session.json`. It refuses to replace existing files. The event file contains kept trials only. Each interval is 5.1 seconds long, begins 1.5 seconds before the audible cue, and uses packet `local_timestamp` values relative to the first recorded packet, including 32-bit timestamp wraparound. The program prints an exporter command after finalizing the files.

## Participant safety and consent

- Get informed consent from every participant before recording. Use participant codes only in file metadata.
- Use a crash mat and a spotter for every fall trial. Stop if the participant or spotter is unsure or uncomfortable.
- Do not ask participants to perform a fall without the mat and spotter in place.
- The collector is a research tool, not a medical or emergency system.

## Keep sessions consistent

- Keep sender and receiver positions fixed throughout a session and record both positions in the session metadata.
- Label every trial honestly; discard a trial if it was interrupted, performed incorrectly, or otherwise unsuitable.
- Keep each person, and each complete session, entirely within one of `train`, `val`, or `test`. Never split overlapping windows or clips from the same person across those splits.
- Store recordings and participant data only in approved private storage. Never commit recordings, participant details, or dataset files to the public repository.
