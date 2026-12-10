// Antigravity PreToolUse guard (factory template v1).
// Blocks forbidden git/gh commands and writes to protected factory/rule files.
import { readFileSync } from 'node:fs';
import { relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const FILE_TOOLS = new Set([
  'write_file',
  'edit_file',
  'write_to_file',
  'replace_file_content',
  'multi_replace_file_content',
  'delete_file',
]);

const PROTECTED_DIR_RE = /(?:^|\/)(\.github|\.claude|\.agents)(?:\/|$)/i;
const PROTECTED_FILE_RE = /(?:^|\/)(factory\.config\.json|design\.config\.json|agents\.md|claude\.md|gemini\.md)$/i;

const DENIED_COMMANDS = [
  { re: /\bgh\s+pr\s+merge\b/i, label: 'gh pr merge' },
  { re: /\bgh\s+pr\s+review\b/i, label: 'gh pr review' },
  { re: /\bgh\s+api\b/i, label: 'gh api' },
  { re: /\bgh\s+secret\b/i, label: 'gh secret' },
  { re: /\bgh\s+repo\s+(?:edit|delete)\b/i, label: 'gh repo edit/delete' },
  { re: /\bgh\s+ruleset\b/i, label: 'gh ruleset' },
  { re: /\bgit\s+push\b[^\n;|&]*(?:\s--force(?:-with-lease)?\b|\s-[a-zA-Z]*f\b)/i, label: 'git push --force' },
  { re: /\bgit\s+push\b[^\n;|&]*(?:\s|:|refs\/heads\/)main(?:\s|$|[;&|])/i, label: 'git push to main' },
  { re: /\bgit\s+push\b[^\n;|&]*--tags\b/i, label: 'git push --tags' },
  { re: /\bgit\s+tag\s+(?!-l\b|--list\b)/i, label: 'git tag modification' },
];

const REDIRECT_TO_PROTECTED_RE =
  /(?:>>?|\btee\b(?:\s+-a)?)\s*["'`]?[^\s"'`;|&]*(?:(?:\.github|\.claude|\.agents)(?:[/\\]|$|[\s"'`;|&])|(?:factory\.config\.json|design\.config\.json|agents\.md|claude\.md|gemini\.md)(?:$|[\s"'`;|&]))/i;

const SHELL_MUTATE_CMD_RE =
  /(?:\b(?:rm|del|erase|mv|move|ren|rename|cp|copy|remove-item|set-content|add-content|out-file|move-item|rename-item|copy-item)\b|\bsed\s+-i\b|\bgit\s+(?:rm|mv)\b)/i;

const PROTECTED_IN_CMD_RE =
  /(?:^|[\s"'`./\\])(?:\.github|\.claude|\.agents)(?:[/\\]|$|[\s"'`;|&])|(?:^|[\s"'`./\\])(?:factory\.config\.json|design\.config\.json|agents\.md|claude\.md|gemini\.md)(?:$|[\s"'`;|&])/i;

function toPosix(p) {
  return p.replace(/\\/g, '/');
}

function isProtectedPath(rawPath, workspacePaths) {
  if (typeof rawPath !== 'string' || rawPath.trim() === '') return false;
  const normalized = toPosix(rawPath.trim());
  const candidates = [normalized];

  if (Array.isArray(workspacePaths)) {
    const absTarget = resolve(rawPath);
    for (const ws of workspacePaths) {
      if (typeof ws !== 'string' || !ws) continue;
      const rel = toPosix(relative(resolve(ws), absTarget));
      if (rel && !rel.startsWith('..')) candidates.push(rel);
    }
  }

  return candidates.some((c) => PROTECTED_DIR_RE.test(c) || PROTECTED_FILE_RE.test(c));
}

function deny(reason) {
  return { decision: 'deny', reason };
}

export function evaluate(payload) {
  const name = String(payload?.toolCall?.name ?? '').toLowerCase();
  const args = payload?.toolCall?.args ?? {};

  if (FILE_TOOLS.has(name)) {
    const targetPath = args.Path ?? args.TargetFile ?? args.path ?? args.file_path ?? '';
    if (isProtectedPath(targetPath, payload?.workspacePaths)) {
      return deny(`Factory guard blocked ${name} on protected path "${targetPath}". Ask the human owner.`);
    }
    return { decision: 'allow' };
  }

  if (name === 'run_command') {
    const cmd = String(args.CommandLine ?? args.command ?? '');
    for (const rule of DENIED_COMMANDS) {
      if (rule.re.test(cmd)) {
        return deny(`Factory guard blocked command matching "${rule.label}". Ask the human owner.`);
      }
    }
    if (REDIRECT_TO_PROTECTED_RE.test(cmd) || (SHELL_MUTATE_CMD_RE.test(cmd) && PROTECTED_IN_CMD_RE.test(cmd))) {
      return deny('Factory guard blocked shell modification targeting a protected factory/rule path. Ask the human owner.');
    }
    return { decision: 'allow' };
  }

  return { decision: 'allow' };
}

function main() {
  const raw = readFileSync(0, 'utf8').trim();
  if (!raw) {
    process.stdout.write(JSON.stringify(deny('Factory guard received empty hook payload.')));
    return;
  }
  let payload;
  try {
    payload = JSON.parse(raw);
  } catch {
    process.stdout.write(JSON.stringify(deny('Factory guard could not parse hook payload JSON.')));
    return;
  }
  process.stdout.write(JSON.stringify(evaluate(payload)));
}

const isMain =
  Boolean(process.argv[1]) &&
  (process.platform === 'win32'
    ? resolve(fileURLToPath(import.meta.url)).toLowerCase() === resolve(process.argv[1]).toLowerCase()
    : resolve(fileURLToPath(import.meta.url)) === resolve(process.argv[1]));

if (isMain) main();
