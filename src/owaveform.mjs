// Where owaveform comes from: a checkout beside this one if there is one (its
// TypeScript sources, so run under tsx), else the published packages
// (`npm install` here, then plain node). OWAVEFORM=npm or =checkout decides
// it outright. The choice is printed: a check should say what it checked with.
// The kernel must be 0.2.0 or later, the first to compute past 32 bits.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fs.realpathSync(fileURLToPath(new URL('..', import.meta.url)));
const packages = new URL('../../owaveform/packages/', import.meta.url);
const asked = process.env.OWAVEFORM ?? '';
if (!['', 'npm', 'checkout'].includes(asked)) {
  throw new Error(`OWAVEFORM=${asked}: expected npm or checkout`);
}
const checkout =
  asked === 'checkout' || (asked === '' && fs.existsSync(new URL('kernel/src/index.ts', packages)));

async function load(name) {
  if (checkout) {
    try {
      return await import(new URL(`${name}/src/index.ts`, packages).href);
    } catch (err) {
      // what plain node says depends on its version: it cannot load .ts at all,
      // or it can but not find the .js names TypeScript imports by
      if (!['ERR_UNKNOWN_FILE_EXTENSION', 'ERR_MODULE_NOT_FOUND'].includes(err.code)) throw err;
      throw new Error(
        'the owaveform checkout beside this one is TypeScript, which plain node cannot run.\n' +
          'From sel2rtl, use its tsx: ../owaveform/tools/bench/node_modules/.bin/tsx ' +
          `${process.argv[1] ? path.relative(root, fs.realpathSync(process.argv[1])) : '<script>'}\n` +
          '(no tsx there, or a file still missing: `pnpm install` in owaveform first),\n' +
          'or OWAVEFORM=npm for the published packages',
        { cause: err },
      );
    }
  }
  try {
    return await import(`@owaveform/${name}`);
  } catch (err) {
    if (err.code !== 'ERR_MODULE_NOT_FOUND') throw err;
    throw new Error(
      'owaveform not found: run `npm install` in sel2rtl, or clone owaveform beside it',
      { cause: err },
    );
  }
}

export const { parse } = await load('grammar');
export const { elaborate, simulate } = await load('kernel');

const version = () => {
  const entry = createRequire(import.meta.url).resolve.paths('@owaveform/kernel')
    .map((d) => `${d}/@owaveform/kernel/package.json`)
    .find((f) => fs.existsSync(f));
  return entry ? JSON.parse(fs.readFileSync(entry, 'utf8')).version : 'unknown';
};
console.log(checkout ? '[owaveform] the checkout beside this one' : `[owaveform] npm ${version()}`);
