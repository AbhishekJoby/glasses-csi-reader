# ESP32-S3 receiver firmware: packet loss and delayed output

The host tools expect the receiver to run Espressif's
[`esp-csi`](https://github.com/espressif/esp-csi) `examples/get-started/csi_recv` and the
transmitter `csi_send`. With the stock examples at 921600 baud, about 18% of packets are
lost, and output continues for a couple of seconds after the transmitter is switched off.
Both come from the same bottleneck, and the fix is in the receiver firmware.

## Cause

Measured on `samples/esp32s3_raw.log` (30 s, stock firmware, UART console at 921600 baud):

| Quantity | Value |
|---|---|
| Serial data rate in the log | 92.3 kB/s |
| UART capacity at 921600 baud (8N1, 10 bits per byte) | 92.2 kB/s |
| Bytes per packet (1,163 B `CSI_DATA` line + 75 B `compensate_gain` log line) | ~1,238 B |
| Most packets the link can carry (92.2 kB/s ÷ 1,238 B) | 74.5 /s |
| Packets received | 74.6 /s |
| Packets sent (`id` rate) | 91 /s |

The link is completely full. In `csi_recv`:

- **`id` is the sender's sequence number.** It is read from the ESP-NOW payload
  (`*(uint32_t *)(info->payload + 15)`), so a gap in `id` is a packet the receiver never
  printed. Time gaps grow by about 11 ms per missing ID, and no lines are corrupted, so the
  packets are lost on the receiver before printing, not on the serial cable.
- **Printing happens inside the Wi-Fi CSI callback,** using `ets_printf`, which blocks until
  the UART has room. Each packet keeps the Wi-Fi task busy for about 13 ms of serial time,
  while the sender transmits every 10 ms.
- **Unprinted packets wait in `CONFIG_ESP_WIFI_DYNAMIC_RX_BUFFER_NUM=128` receive buffers.**
  Once those fill, new packets are dropped. That accounts for the loss. When the sender
  stops, up to 128 queued packets × ~13 ms ≈ **1.7 s** of old data still drains out. That
  accounts for the delayed output.

## Fix: LLTF only, no per-packet log line

The host tools record and display only the LLTF segment by default. HT-LTF triples the line
length and is not otherwise used. In `csi_recv/main/app_main.c`, in the
`wifi_csi_config_t` used for ESP32-S3 (the generic branch, not the C5/C6/C61 one):

```c
wifi_csi_config_t csi_config = {
    .lltf_en           = true,
    .htltf_en          = false,   // was true
    .stbc_htltf2_en    = false,   // was true
    .ltf_merge_en      = false,   // was true; has no effect without HT-LTF
    .channel_filter_en = true,
    .manu_scale        = false,
    .shift             = false,
};
```

Then silence the per-packet `compensate_gain ...` info log. Gain compensation itself still
applies to the printed values. Add this at the start of `app_main()`:

```c
esp_log_level_set("csi_recv", ESP_LOG_WARN);
```

Rebuild and flash the receiver: `idf.py build`, then `idf.py -p COMx flash`. The sender
needs no change.

Expected result: about 400 B per packet (estimated from the sample's LLTF values), or about
40 kB/s at 100 packets/s. That is ~43% of the link, so the receive buffers stay empty, loss
should fall close to zero, and output should stop as soon as the sender stops.

The parser accepts the resulting HT LLTF-only packets: `sig_mode=1`, `len=128`, with either
bandwidth (parser version 1.1.0). **Unverified:** that the driver reports exactly `len=128`
with HT-LTF disabled. If it reports something else, the viewer's `unsupported` count rises
and recording skips those packets. Capture a short log and check before collecting data.

## Verifying on hardware

1. Run `python -m esp32_stream.viewer --port COM5 --baud 921600`. The status line shows
   serial throughput as `kB/s (N% of link)`. Above 90%, a warning says the link is
   saturated. After the fix, expect about 40–45% and `missing IDs` under 1–2%.
2. Switch off the transmitter. New columns should stop appearing in the heatmap almost
   immediately, not after a couple of seconds.
3. Capture a fresh 30 s log (`python tools\capture_log.py COM5 921600 30`) and check the
   statistics with `python -m esp32_stream.reader --replay esp32s3_raw.log`.

## If the link is still too busy

- Raise the console baud (`CONFIG_ESP_CONSOLE_UART_BAUDRATE`, e.g. 2000000), and pass the
  same `--baud` to the tools. Check that the board's USB-UART bridge supports the rate.
- Lower `CONFIG_SEND_FREQUENCY` in `csi_send` (default 100 packets/s).
- A smaller `CONFIG_ESP_WIFI_DYNAMIC_RX_BUFFER_NUM` limits how stale data can get, but drops
  more packets during bursts. It hides saturation rather than fixing it.

## Host-side change in the same fix

The live reader used pyserial's `readline()`, which reads one byte per call. While the
viewer's drawing thread held the Python GIL, a byte-at-a-time reader fell far behind: in a
benchmark at 92 kB/s with a busy main thread, only 0.5% of the data was consumed on time.
That added a second backlog in the PC's serial driver. The reader now reads everything that
is waiting in one call, and on Windows it requests a 256 KiB driver receive buffer.
