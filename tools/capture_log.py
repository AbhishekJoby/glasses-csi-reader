import serial, sys, time

port = sys.argv[1]                      # e.g. COM5
baud = int(sys.argv[2])                 # your csi_recv console baud rate
seconds = int(sys.argv[3]) if len(sys.argv) > 3 else 30
out = "esp32s3_raw.log"

with serial.Serial(port, baud, timeout=1) as ser, open(out, "w", encoding="utf-8", newline="") as f:
    end = time.time() + seconds
    n = 0
    while time.time() < end:
        line = ser.readline().decode("utf-8", errors="replace")
        if line:
            f.write(line)
            n += 1
print(f"Wrote {n} lines to {out}")