import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const webDirectory = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(webDirectory, "../..");
const virtualEnvPython = path.join(
  projectRoot,
  ".venv",
  process.platform === "win32" ? "Scripts" : "bin",
  process.platform === "win32" ? "python.exe" : "python",
);
const python = process.env.PYTHON
  || (existsSync(virtualEnvPython)
    ? virtualEnvPython
    : process.platform === "win32" ? "python" : "python3");

const processes = [];
let stopping = false;
let exitCode = 0;

function finishIfStopped() {
  if (stopping && processes.every(({ finished }) => finished)) {
    process.exit(exitCode);
  }
}

function stop(code) {
  if (!stopping) {
    stopping = true;
    exitCode = code;
    for (const { child, finished } of processes) {
      if (!finished) {
        child.kill();
      }
    }
  }
  finishIfStopped();
}

function start(name, command, args, cwd) {
  const child = spawn(command, args, {
    cwd,
    stdio: "inherit",
    windowsHide: true,
  });
  const runningProcess = { name, child, finished: false };
  processes.push(runningProcess);

  child.on("error", (error) => {
    console.error(`Could not start ${name}: ${error.message}`);
    stop(1);
  });
  child.on("close", (code, signal) => {
    runningProcess.finished = true;
    if (!stopping) {
      if (code !== 0) {
        console.error(`${name} exited${signal ? ` after ${signal}` : ` with code ${code ?? 1}`}.`);
      }
      stop(code ?? 1);
    } else {
      finishIfStopped();
    }
  });
}

process.on("SIGINT", () => stop(0));
process.on("SIGTERM", () => stop(0));

start(
  "FastAPI",
  python,
  ["-m", "uvicorn", "frontend.api.server:app", "--host", "127.0.0.1", "--port", "8000"],
  projectRoot,
);
start(
  "Vite",
  process.execPath,
  [path.join(webDirectory, "node_modules", "vite", "bin", "vite.js"), ...process.argv.slice(2)],
  webDirectory,
);
