# Project Kestrel: design notes (fictional sample)

Kestrel is a habit-tracking mobile app. These are my running notes on the architecture decisions.

## Stack
- Mobile client: Flutter, chosen over React Native because the team already knew Dart and we wanted one rendering engine on iOS and Android.
- Backend: Python with FastAPI, deployed as containers.
- Database: PostgreSQL 16. We considered MongoDB but habit streaks are highly relational (users, habits, check-ins), so SQL won.

## Offline-first sync
Check-ins are written to a local SQLite database on the phone first, then synced. Conflicts are resolved with "last write wins" per check-in, using the device timestamp. We accepted that trade-off because two devices editing the same check-in at once is rare.

## Streak calculation
A streak is the number of consecutive days with at least one check-in for a habit, computed in the user's local time zone. A "grace day" lets a user miss one day per 30 days without breaking the streak. Streaks are recomputed server-side nightly at 03:00 UTC and also on every sync.

## Notifications
Reminders are scheduled on the device, not pushed from the server, so they still work offline. The server only sends push notifications for social features (a friend cheering your streak).

## Open questions
- Should grace days be configurable per habit?
- Do we need end-to-end encryption for journal notes attached to check-ins?
