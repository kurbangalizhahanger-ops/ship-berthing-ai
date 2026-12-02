# Milestone 13: GitHub Repository and GitHub Pages Deployment

The public demo is static: HTML, JavaScript and JSON. It needs **no Python backend**. GitHub Pages serves the repository files as they are.

## 1. Create the GitHub repository
1. Sign in at github.com and click **New repository**.
2. Name: `ship-berthing-ai`. Visibility: **Public** (GitHub Pages on free accounts requires a public repository).
3. Do **not** tick "Add a README", ".gitignore" or "license". The project already has them.
4. Click **Create repository** and copy its URL, `https://github.com/kurbangalizhahanger-ops/ship-berthing-ai.git`.

## 2. Upload the project
In a terminal in the project folder (the repository is already initialised and committed locally):
```powershell
git remote add origin https://github.com/kurbangalizhahanger-ops/ship-berthing-ai.git
```
```powershell
git branch -M main
```
```powershell
git push -u origin main
```
GitHub will ask you to sign in in the browser the first time.

**What gets uploaded:**
* The trained models (`models/ppo_berthing/selected_model.zip`, which is used in the report, plus `best_model.zip` and `final_model.zip`, each about 2 MB), the trajectory JSON and the results.
* Intermediate checkpoints and per-episode monitor logs are excluded by `.gitignore` (`models/ppo_berthing/checkpoints/`, `models/ppo_berthing/monitor/`) to keep the repository small. Fig. 11 is already rendered, so the figure does not need the monitor logs.

## 3. How the public demo files are organised
```
/index.html                     redirects to visualization/
/visualization/index.html       the 3D console
/visualization/*.js, style.css
/data/trajectories/manifest.json + *.json
```
The viewer loads data with the relative path `../data/trajectories/`. It therefore works both locally (when the repository root is served) and on Pages, where the site root is `https://<user>.github.io/ship-berthing-ai/`.

## 4. Configure GitHub Pages
1. Open the repository → **Settings** → **Pages**.
2. Under "Build and deployment", set **Source** to **Deploy from a branch**.
3. Branch: **main**, folder **/ (root)**, then **Save**.
4. Wait 1–2 minutes. The page shows "Your site is live at …".

**Final public URL format:**
* `https://kurbangalizhahanger-ops.github.io/ship-berthing-ai/` redirects to
* `https://kurbangalizhahanger-ops.github.io/ship-berthing-ai/visualization/`

## 5. Relative asset paths (common pitfalls)
* Never start a path with `/`. On Pages, `/data/...` points to `https://<user>.github.io/data/...`, which is the wrong repository.
  Use `../data/...` from `visualization/`, as the code does.
* File names are **case-sensitive** on Pages, unlike on Windows. `S4_PPO.json` and `s4_ppo.json` are different files.
* The empty file `.nojekyll` in the root stops GitHub's Jekyll processor from ignoring or altering files.

## 6. Loading JSON
Browsers block `fetch()` from `file://` pages. That is why double-clicking `index.html` shows "DATA NOT FOUND".
To test locally, serve the repository root:
```powershell
python -m http.server 8000
```
Then open `http://localhost:8000/visualization/`. On GitHub Pages, everything is served over HTTPS, so `fetch()` works.

## 7. Test after deployment
1. Open the public URL in a desktop browser (Chrome, Edge or Firefox).
2. The status chip should change from LOADING to APPROACHING, and the scenario list should show 15 scenarios.
3. Press **Start**. Both ships should move, the telemetry should update, and at the end the outcome panel should show the recorded result.
4. Open the developer tools (F12) → **Console** and check for errors. A **404** on a JSON file means a wrong path or wrong capitalisation.
5. Test the wind and current selectors, the controller selector, the trajectory toggles, playback speed and the camera views.
6. Try a phone-width window: the panel moves below the 3D view.
