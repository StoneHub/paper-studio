import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const viteBin = fileURLToPath(new URL('../node_modules/vite/bin/vite.js', import.meta.url));
const tuningServer = fileURLToPath(new URL('./tuning-server.mjs', import.meta.url));
const viteArgs = ['--host', '0.0.0.0', ...process.argv.slice(2)];

const children = [
  spawn(process.execPath, [tuningServer], {
    stdio: 'inherit',
    env: { ...process.env, TUNING_PORT: process.env.TUNING_PORT ?? '5174' },
  }),
  spawn(process.execPath, [viteBin, ...viteArgs], {
    stdio: 'inherit',
    env: process.env,
  }),
];

for (const child of children) {
  child.on('exit', (code, signal) => {
    for (const other of children) {
      if (other !== child && other.exitCode === null) {
        other.kill('SIGTERM');
      }
    }
    if (signal) {
      process.kill(process.pid, signal);
    } else {
      process.exitCode = code ?? 1;
    }
  });
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

function shutdown() {
  for (const child of children) {
    if (child.exitCode === null) {
      child.kill('SIGTERM');
    }
  }
}
