import { networkInterfaces } from 'node:os';
import { fileURLToPath } from 'node:url';
import { mkdir } from 'node:fs/promises';
import QRCode from 'qrcode';

const port = Number(process.argv[2] ?? process.env.PORT ?? 5173);
const outDir = new URL('../.codex-qa/', import.meta.url);

const interfaces = networkInterfaces();
const addresses = Object.entries(interfaces)
  .flatMap(([name, entries]) =>
    (entries ?? [])
      .filter((entry) => entry.family === 'IPv4' && !entry.internal)
      .map((entry) => ({ name, address: entry.address })),
  )
  .filter(({ address }) => address.startsWith('192.168.') || address.startsWith('10.') || address.startsWith('172.') || address.startsWith('100.'));

const wifi = addresses.find(({ address }) => address.startsWith('192.168.') || address.startsWith('10.') || address.startsWith('172.'));
const tailscale = addresses.find(({ address }) => address.startsWith('100.'));
const selected = [
  wifi && ['wifi', `http://${wifi.address}:${port}/`, `http://${wifi.address}:${port}/tuning.html`],
  tailscale && ['tailscale', `http://${tailscale.address}:${port}/`, `http://${tailscale.address}:${port}/tuning.html`],
].filter(Boolean);

if (selected.length === 0) {
  throw new Error('No Wi-Fi or Tailscale IPv4 address found.');
}

await mkdir(outDir, { recursive: true });

for (const [label, appUrl, tuningUrl] of selected) {
  await writeQr(`dev-server-${label}`, `${label.toUpperCase()} SIMULATOR`, appUrl);
  await writeQr(`dev-tuning-${label}`, `${label.toUpperCase()} TUNING`, tuningUrl);
}

async function writeQr(fileBase, title, url) {
  const svgPath = fileURLToPath(new URL(`${fileBase}.svg`, outDir));
  const pngPath = fileURLToPath(new URL(`${fileBase}.png`, outDir));
  const qrOptions = {
    type: 'svg',
    margin: 2,
    width: 512,
    color: {
      dark: '#17231d',
      light: '#ffffff',
    },
  };
  await QRCode.toFile(svgPath, url, qrOptions);
  await QRCode.toFile(pngPath, url, { ...qrOptions, type: 'png' });
  const terminalQr = await QRCode.toString(url, { type: 'terminal', small: true });
  console.log(`\n${title}: ${url}`);
  console.log(svgPath);
  console.log(pngPath);
  console.log(terminalQr);
}
