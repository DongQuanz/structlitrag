import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const scriptDirectory = path.dirname(fileURLToPath(import.meta.url));
const repositoryRoot = path.resolve(scriptDirectory, "..", "..");
const excludedDirectories = new Set([".git", ".venv", "node_modules", "venv"]);
const markdownLinkPattern = /!?\[[^\]]*]\(([^)\s]+)(?:\s+["'][^"']*["'])?\)/g;
const failures = [];

function collectMarkdownFiles(directory) {
  const files = [];
  for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
    if (entry.isDirectory() && excludedDirectories.has(entry.name)) {
      continue;
    }

    const entryPath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...collectMarkdownFiles(entryPath));
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith(".md")) {
      files.push(entryPath);
    }
  }
  return files;
}

function isExternalLink(target) {
  return /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(target);
}

for (const markdownFile of collectMarkdownFiles(repositoryRoot)) {
  const source = fs.readFileSync(markdownFile, "utf8");
  for (const match of source.matchAll(markdownLinkPattern)) {
    const rawTarget = match[1].replace(/^<|>$/g, "");
    if (!rawTarget || rawTarget.startsWith("#") || isExternalLink(rawTarget)) {
      continue;
    }

    const pathPart = decodeURIComponent(rawTarget.split("#", 1)[0].split("?", 1)[0]);
    if (!pathPart) {
      continue;
    }

    const resolvedTarget = path.resolve(path.dirname(markdownFile), pathPart);
    const relativeTarget = path.relative(repositoryRoot, resolvedTarget);
    const sourceName = path.relative(repositoryRoot, markdownFile);

    if (relativeTarget.startsWith("..") || path.isAbsolute(relativeTarget)) {
      failures.push(`${sourceName}: link escapes the repository: ${rawTarget}`);
    } else if (!fs.existsSync(resolvedTarget)) {
      failures.push(`${sourceName}: target does not exist: ${rawTarget}`);
    }
  }
}

if (failures.length > 0) {
  console.error("Markdown link validation failed:\n");
  for (const failure of failures) {
    console.error(`- ${failure}`);
  }
  process.exit(1);
}

console.log("Markdown local links are valid.");
