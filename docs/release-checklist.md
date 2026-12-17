# Release checklist — deployment and operations

## Current deployment

- Public URL: https://low-code-ml-platform.vercel.app/
- Repository: https://github.com/CROWNxLUFFY/low-code-ml-platform
- Production branch: main
- Hosting: Vercel Flask runtime with separate preview and production signing keys.
- Database / Supabase: not configured or needed.
- Release evidence: production root and health returned HTTP 200; each of three sample ML workflows passed live API training, model export and prediction.

## Local setup and checks

Use Python 3.12 and create a virtual environment. Install requirements, start the Flask development server and run the tests:

```bash
git clone https://github.com/CROWNxLUFFY/low-code-ml-platform.git
cd low-code-ml-platform
python -m venv .venv
# Activate the virtual environment appropriate for your operating system.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
node --check public/app.js
python app.py
```

The local dashboard runs at http://127.0.0.1:5000. Local development can use an ephemeral signing key; models become invalid on process restart unless a stable development key is set.

## Environment configuration

| Variable | Required where | Purpose |
|---|---|---|
| MODEL_SIGNING_KEY | Preview and production, distinct high-entropy values | Authenticate .mlmodel artifacts before deserialization |
| PORT | Optional local use | Local Flask development port |
| ML_REQUIRE_SIGNING_KEY | Optional development/testing | Disable fallback to ephemeral local signing keys |

Never put the actual signing key in Git, UI code, or public documentation. Generate a unique 32-byte random hex value for each environment, store it as a confidential Vercel environment variable, and redeploy after changes. A rotation invalidates existing models issued with the old key, so users must retrain/export. Preview artifacts are not interchangeable with production artifacts.

## Release procedure

1. Make changes on a feature branch and run the tests locally.
2. Ensure GitHub Actions passes before merging.
3. Verify the linked Vercel preview uses the correct branch and preview signing secret.
4. Confirm the homepage, JavaScript, styles, /api/health, sample CSVs, profile, training, all three tasks, export and inference. Check error cases (wrong schema, tampered artifact, oversized file).
5. Check browser behavior on mobile/desktop and download actions; inspect cloud function logs, duration and resource usage.
6. Merge to main only after review; Vercel builds the production deployment from main.
7. Confirm production deployment state is READY and the intended public domain is assigned.
8. Re-run live smoke tests using only synthetic data. Check logs for runtime errors.
9. Retain the previous known-good deployment and Git history for rollback. If essential functionality fails, revert the offending commit or restore the known-good production deployment; verify the domain and investigate on preview first.

## Operational caveats

The public project does not guarantee enterprise availability, authentication, or unlimited training. File and model sizes, function time limits, CPU/memory and hosting quotas can limit experiments. Configure deployment-layer request throttling and monitoring before expanding public use; they are not currently provided by a shared application database. Review dependencies, security logs and deployment costs as the project grows. Do not upload private or regulated datasets to the public demonstration.

## Status checklist (initial release)

- [x] Modular Flask app and responsive dashboard code
- [x] Automated unit tests and JavaScript syntax checks
- [x] Preview and production model-signing secrets created
- [x] Production branch merged and public domain verified
- [x] Health and all three synthetic API workflows verified in production
- [ ] Full desktop/mobile visual browser review
- [ ] Load/performance tests and deployment-layer rate limiting review
- [ ] Integrated external labeled test-file evaluation (future feature)
