# GitHub, Step by Step

Use **Command Prompt** (or VS Code's terminal set to Command Prompt). Replace `<lead>` with the lead's GitHub username, `<repo>` with the repo name, and `<name>` with your first name.

---

## Part 1: Lead, tonight (create the repo)

**1. Create the empty repo on GitHub**
1. Go to github.com → click **+** (top-right) → **New repository**.
2. Repository name: e.g. `hackathon-2026`. Visibility: **Private** (you can make it public at submission).
3. **Leave every "Add" box unticked** (no README, no .gitignore, no license). We already have our own files.
4. Click **Create repository**.

**2. Put the starter files in a local folder**
Make a folder (e.g. `C:\code\hackathon-2026`) and copy in: `requirements.txt`, `.gitignore`, `.env.example`, `download_models.py`, `SETUP_STEPS.md`, `TEAM_GUIDE.md`, `GITHUB_STEPS.md`.
Create empty folders with a placeholder file so Git keeps them:
```bat
cd C:\code\hackathon-2026
mkdir app ui db eval data tests scripts
for %d in (app ui db eval data tests scripts) do type nul > %d\.gitkeep
```

**3. Check nothing secret will be uploaded**
```bat
git init
git branch -M main
git status
```
The list must **not** include `.env` or `.venv`. If it does, `.gitignore` is missing or misnamed: it must be exactly `.gitignore`, not `.gitignore.txt`.

**4. Make the first commit and push**
```bat
git add .
git commit -m "Initial skeleton"
git remote add origin https://github.com/<lead>/<repo>.git
git push -u origin main
```
The first push opens a browser window asking you to sign in to GitHub. Sign in and click **Authorize**. This happens only once per laptop.

**5. Add the three teammates**
On the repo page: **Settings** → **Collaborators** → **Add people** → type each GitHub username → **Add**.
Each teammate must **accept the invite** (from their email, or github.com/notifications) before they can push.

---

## Part 2: Teammates, tonight (get the repo)

**1. Accept the invite** from your email or github.com/notifications.

**2. Clone the repo**
```bat
mkdir C:\code
cd C:\code
git clone https://github.com/<lead>/<repo>.git
cd <repo>
code .
```
If a browser window opens, sign in to GitHub and click **Authorize**.

**3. Set up your environment** by following `SETUP_STEPS.md`.

---

## Part 3: The loop for every task, tomorrow

Do these steps **every time** you start something new.

**1. Get the latest main**
```bat
git checkout main
git pull
```

**2. Make a branch for this one task**
```bat
git checkout -b <name>/<task>
```
Example: `git checkout -b vaibhav/reranker`. The bottom-left corner of VS Code shows which branch you're on.

**3. Work, then save your progress in small commits**
```bat
git status
git add .
git commit -m "Add reranker with top-k setting"
```
Run `git status` before `git add .` and check that `.env` isn't listed.

**4. Push your branch**
```bat
git push -u origin <name>/<task>
```
(After the first push of a branch, plain `git push` is enough.)

**5. Open a pull request**
1. On the repo page, click the yellow **Compare & pull request** button.
2. Check that it says **base: main ← compare: `<name>/<task>`**.
3. Write a one-line title, then click **Create pull request**.
4. Post the link in the group chat.

**6. The lead merges it**
Lead: open the pull request → **Files changed** (1-minute look) → **Merge pull request** → **Confirm merge** → **Delete branch**.

**7. Everyone updates**
After each merge, everyone runs:
```bat
git checkout main
git pull
```
Then start the next task from step 2.

**Rhythm:** each task should take 30–60 minutes, ending with a pull request. Small pull requests merge cleanly; big ones conflict.

---

## Part 4: When main moved while you were working

If your task is long and others have merged meanwhile, bring their changes into your branch:
```bat
git add .
git commit -m "WIP"
git checkout main
git pull
git checkout <name>/<task>
git merge main
```
If there's no conflict, carry on. If there is, see Part 5.

---

## Part 5: Merge conflicts

1. VS Code's **Source Control** panel (`Ctrl+Shift+G`) lists the conflicting files under **Merge Changes**.
2. Open the file and click **Resolve in Merge Editor**.
3. For each conflict, choose **Accept Incoming**, **Accept Current** or **Accept Combination**, or edit the result by hand.
4. Click **Complete Merge**, then:
   ```bat
   git add .
   git commit -m "Resolve merge conflict"
   git push
   ```
If the conflict is in someone else's file, ask them before choosing.

---

## Part 6: Doing it with clicks in VS Code (optional)

- **Source Control panel** (`Ctrl+Shift+G`): click **+** next to files to stage them, type a message, click **Commit**.
- **Publish Branch / Sync Changes** button: pushes your branch.
- **Bottom-left branch name**: click it to switch branches or create a new one.

The commands above and these buttons do the same thing. Use whichever you prefer.

---

## Part 7: Fixing common mistakes

| What happened | Fix |
|---|---|
| Push rejected: "updates were rejected" | `git pull`, then `git push` again |
| You want to throw away changes to one file | `git restore <file>` |
| You committed on `main` by mistake (not pushed yet) | `git checkout -b <name>/<task>` (your commits move with you), then `git checkout main` and `git reset --hard origin/main` |
| You can't tell which branch you're on | Look at the bottom-left of VS Code, or run `git branch` |
| **`.env` with your Groq key got pushed** | **Delete that key in the Groq console and create a new one immediately.** Deleting the file from Git doesn't help: anything pushed stays in the history |

---

## Part 8: Submission (lead, at the end)

1. Everyone pushes their last work, and the lead merges every open pull request.
2. **Check that no key is anywhere in the repo or its history.** Groq keys start with `gsk_`:
   ```bat
   git checkout main
   git pull
   git grep -n "gsk_"
   git log -p | findstr "gsk_"
   ```
   Both must print nothing. If either finds a key, delete that key in the Groq console before going further.
3. Mark the submitted version:
   ```bat
   git tag submission
   git push origin submission
   ```
4. If the organizers need a public repo: **Settings** → **General** → scroll to **Danger Zone** → **Change visibility** → **Public**.
5. Open the repo link in a private browser window to confirm the judges can see it.
