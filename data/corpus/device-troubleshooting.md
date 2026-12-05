# Device Troubleshooting

Common faults and the steps to resolve them before opening a support ticket.

## Device will not power on

Charge the device with the supplied charger for at least 30 minutes, then hold the
power button for 15 seconds to force a restart. A device that has been fully discharged
for several weeks can take up to 2 hours before it shows a charging indicator.

If the charging LED never lights, try a second cable and outlet. If there is still no
response, the unit needs service.

## Factory reset

A factory reset erases all local data and returns firmware settings to defaults; it
does not downgrade the firmware version. Hold the power and volume-down buttons for
10 seconds until the recovery menu appears, then choose "Erase all content".

Back up first: a reset cannot be undone, and local data that was never synced is lost.

## Wi-Fi keeps disconnecting

Most disconnection reports come from 2.4 GHz networks with channel congestion. Move the
device within 5 metres of the access point to test. Set the router to a fixed channel
(1, 6 or 11) rather than auto. Disable band steering if the router has it; the device
chooses its own band and re-steering mid-session drops the connection.

Networks with a captive portal are not supported for background sync.

## Firmware update fails

An update needs at least 1.5 GB of free space and 40% battery. Failures with error
`FW-104` mean the downloaded image did not match its checksum; clear the update cache
under Settings → System → Storage and retry on a different network.

If an update is interrupted by a power loss the device boots into recovery and
re-downloads the image automatically. Do not disconnect it during recovery.

## Battery drains quickly

Check Settings → Device → Battery Health for the cycle count and capacity. Rapid drain
with a healthy battery is usually caused by a background sync loop: open Settings →
Cloud → Sync status and look for an item retrying repeatedly. Removing that item from
the sync folder resolves it.

See the warranty document for when a degraded battery qualifies for replacement.

## Screen is unresponsive in one area

Run the built-in digitizer test from the recovery menu. A dead zone that appears in the
test is a hardware fault and is covered by the warranty unless the glass is cracked.
