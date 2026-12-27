# Descent

You are the model. Your loss starts at 10.82 (pure guessing) and falls each time you prove a skill.

**Start:** double-click `start.cmd`, then open http://localhost:4747. The first start on a new computer needs [uv](https://docs.astral.sh/uv/) and downloads PyTorch.

| Where | What |
|---|---|
| `descent/content/` | Base camp, the 13 worlds and the exam, one Python file each |
| `descent/labkit.py` | the helpers your code can use (`track`, `show`, `TinyGPT`, ...) |
| `data/progress.json` | your progress. Back it up, or delete it to start over |
| `web/` | the website, no build step |

**Check a certificate:** `python -m descent.credential credential.json` reruns the submitted code with the original tests. The certificate is self-issued: it shows what the code does, not who wrote it.

**After changing content:** `python build/verify_content.py [world or quest]` runs every reference solution against its tests, with two seeds. `build/play_through.py` plays the whole game against a test server; never point it at your real progress.

Your code runs with your own user rights, as in any local notebook. The server only listens on this computer.

**Licence:** [MIT](LICENSE). The bundled editor and fonts keep their own licences, see [web/vendor/LICENSES.md](web/vendor/LICENSES.md).
