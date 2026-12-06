# Setup, Step by Step (Windows)

Everyone does **Part A**. The RTX 4060 laptop also does **Part B**, which slots into Part A at step A8.
Do all of this **tonight on good Wi-Fi**: the GPU laptop downloads about 4–5 GB.
Free disk space needed: about 10 GB on CPU laptops, about 15 GB on the 4060 laptop.

---

## Part A: Everyone

**A1. Install Python 3.11**
1. Go to python.org/downloads/release/python-3119 and download **Windows installer (64-bit)**.
2. Run it. On the first screen, tick **Add python.exe to PATH**, then click **Install Now**.
3. On the last screen, click **Disable path length limit** (if it's shown), then **Close**.
4. Open **Command Prompt** and check:
   ```bat
   py -3.11 --version
   ```
   Expected: `Python 3.11.9`
   *(If you already have Python 3.12 or 3.13, that also works. Use `py -3.12` or `py -3.13` below instead.)*

**A2. Install Git**
1. Download from git-scm.com and install with all default options.
2. Check: `git --version`
3. Set your identity:
   ```bat
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```

**A3. Install VS Code and three extensions**
1. Install VS Code from code.visualstudio.com.
2. Open the Extensions panel (`Ctrl+Shift+X`) and install **Python**, **Pylance** and **Ruff**.

**A4. Make Command Prompt VS Code's terminal**
This avoids PowerShell's "running scripts is disabled" error when activating the environment.
`Ctrl+Shift+P` → type **Terminal: Select Default Profile** → choose **Command Prompt**.

**A5. Get the project folder**
```bat
git clone https://github.com/<lead>/<repo>.git
cd <repo>
code .
```
*(Before the repo exists, just make an empty folder and open it in VS Code.)*

**A6. Create and activate the virtual environment** (VS Code terminal: `` Ctrl+` ``)
```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```
Your prompt now starts with `(.venv)`. Activate it like this every time you open a new terminal.

**A7. Upgrade pip**
```bat
python -m pip install --upgrade pip
```

**A8. 4060 laptop only: do all of Part B now, then come back to A9.**

**A9. Install the project requirements** (10–20 minutes)
```bat
pip install -r requirements.txt
```

**A10. Create your `.env`**
```bat
copy .env.example .env
```
Open `.env` and set:
- `GROQ_API_KEY=` your own key from console.groq.com → API Keys
- `DEVICE=cpu` (the 4060 laptop sets `DEVICE=cuda`)
- `DATABASE_URL=` your own Neon branch's connection string, once the data owner sends it

**A11. Test Groq with one call**
```bat
python -c "from dotenv import load_dotenv; load_dotenv(); from groq import Groq; r=Groq().chat.completions.create(model='openai/gpt-oss-20b', messages=[{'role':'user','content':'Reply with OK'}]); print(r.choices[0].message.content, r.usage.total_tokens)"
```
Expected: `OK` followed by a token count.

**A12. Download and time the models**
```bat
python download_models.py
```
It prints a timing for each step and ends with `All models cached.`
- A warning about **symlinks** is harmless: Windows just stores the cache using more disk.
- If **rerank 20 candidates** takes over about 1.5 s, that laptop should rerank only the top 10.

**A13. Point VS Code at the environment**
`Ctrl+Shift+P` → **Python: Select Interpreter** → choose the one marked `.venv`.

---

## Part B: RTX 4060 laptop only (between A7 and A9)

**B1. Update the NVIDIA driver**
1. Open the **NVIDIA App** (or install it from nvidia.com), go to **Drivers**, download the latest driver, and use **Express Installation**.
   *(Manual alternative: nvidia.com/drivers → GeForce → RTX 40 Series (Notebooks) → GeForce RTX 4060 Laptop GPU → Windows 11.)*
2. **Restart** the laptop.

**B2. Check the driver**
In Command Prompt:
```bat
nvidia-smi
```
Check two things:
- The GPU name shows **NVIDIA GeForce RTX 4060 Laptop GPU**.
- **CUDA Version** (top-right) is **13.2 or higher**.

**Don't install the CUDA Toolkit.** PyTorch brings its own CUDA libraries; you only need the driver.

**B3. Install PyTorch with CUDA** (inside the activated `.venv`; about 3 GB)
```bat
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```
- **If it says "No matching distribution":** go to pytorch.org/get-started/locally, pick *Stable / Windows / Pip / Python / CUDA 13.x*, and run the command it shows, keeping `torch==2.15.0`.
- **If `nvidia-smi` showed a CUDA version below 13.2 and the driver won't update:**
  ```bat
  pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
  ```
  Then tell the lead to change `torch==2.15.0` to `torch==2.14.0` in `requirements.txt` for everyone.

**B4. Check that PyTorch sees the GPU**
```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `2.15.0+cu132 True NVIDIA GeForce RTX 4060 Laptop GPU`

**B5. Go back and do A9** (`pip install -r requirements.txt`), **then run the B4 check again.**
It must still show `+cu132` and `True`. If it now shows `+cpu` or `False`, pip replaced the GPU build. Fix it:
```bat
pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

**B6. Continue with A10–A13, setting `DEVICE=cuda` in `.env`.**
When you run `download_models.py` (A12), the first line must say `device: cuda (NVIDIA GeForce RTX 4060 Laptop GPU)`.

**B7. Performance settings for tomorrow**
- Keep the laptop **plugged in** (laptop GPUs slow down a lot on battery).
- Windows Settings → System → Power & battery → **Power mode: Best performance**.
- While something runs, `nvidia-smi` in a second terminal shows how much of the 8 GB is in use.

---

## If something goes wrong

| Problem | Fix |
|---|---|
| `py` is not recognized | Re-run the Python installer → Modify → make sure **py launcher** is ticked |
| `activate` blocked / "running scripts is disabled" | You're in PowerShell. Use Command Prompt (step A4) |
| pip error mentioning a path that's too long | Re-run the Python installer and click **Disable path length limit**, then restart |
| `torch.cuda.is_available()` is `False` | Redo B2 (driver), then the force-reinstall command in B5 |
| Groq error 401 | The key is wrong, or `.env` isn't in the folder you're running from |
| Groq error 429 | Rate limit hit: wait a minute, or use a different model for that step |
| Model download very slow or failing | Run `download_models.py` again tonight; it resumes from where it stopped |
