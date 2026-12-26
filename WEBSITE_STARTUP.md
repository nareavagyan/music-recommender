# Music website

Open the **rec-model folder** in VS Code. The “Start music website” folder-open
task starts the saved recommender automatically. Then use:

**http://127.0.0.1:8501**

No notebook cells, model training, or evaluation are required. The first browser
visit may take a moment while the saved model loads. Closing a browser tab does
not stop the server. Reopening the project reuses a healthy server or starts it
again if it stopped. A notebook kernel restart has no effect on this launcher.

VS Code must trust this project and have **Tasks: Allow Automatic Tasks** on.
In this VS Code version that is a user-level setting: it also permits folder-open
tasks in other trusted projects. Keep unfamiliar projects untrusted.

If opening only the notebook rather than the project folder, double-click
**Start Music Website.command**, or run the **Start music website** VS Code task.
The notebook’s website cell uses the same launcher and address.

The launcher uses `/usr/local/bin/python3`, which has this project’s dependencies.
It keeps its server on localhost (only this computer), records the process in
`hybrid_improvement_v1/website_process.json`, and writes startup errors to
`hybrid_improvement_v1/website.log`. It never terminates another application
using port 8501; a conflict is reported instead.

To disable automatic startup, remove `runOptions.runOn` from `.vscode/tasks.json`.
To stop a running server, use its recorded PID after checking that it is the
`improve_app.py` process. Disabling the startup task does not stop an existing server.
