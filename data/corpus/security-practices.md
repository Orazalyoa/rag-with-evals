# Security Practices

How Northwind Devices protects accounts, devices and infrastructure.

## Account protection

Passwords must be at least 12 characters and are checked against a list of known
breached credentials at sign-up and at every password change. We store passwords with
Argon2id.

Five failed sign-in attempts lock the account for 15 minutes. Repeated lockouts trigger
an email to the account owner.

## Multi-factor authentication

MFA is available with a TOTP authenticator app or a hardware security key (WebAuthn).
SMS codes are not offered. Enabling MFA invalidates all existing sessions except the
current one.

Ten single-use recovery codes are generated when MFA is enabled. Losing both the second
factor and the recovery codes means identity verification with support, which takes up
to 5 business days.

## Encryption

Traffic is encrypted with TLS 1.3; TLS 1.0 and 1.1 are refused. Data at rest is
encrypted with AES-256. Files synced to Northwind Cloud are additionally encrypted
client-side with a key derived from the account password, so we cannot read them.

Losing the account password therefore means the synced files cannot be recovered by us.

## Device security

Firmware images are signed and the bootloader refuses an unsigned image. Secure boot
cannot be disabled on consumer devices. Developer units with an unlocked bootloader
display a warning at every start and are not eligible for cloud sync.

## Vulnerability disclosure

Report vulnerabilities to the security team using the address on the trust page. We
acknowledge within 2 business days and aim to ship a fix for a critical issue within
30 days. We do not take legal action against researchers who follow the policy and do
not access other users' data.

A public advisory is published once a fix is available, crediting the reporter unless
they ask otherwise.

## Internal access

Engineer access to production is granted just in time, requires a second approver, and
expires after 8 hours. All production access is logged and reviewed monthly.
