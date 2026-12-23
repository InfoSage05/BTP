# Physics-Anchored CHF Blog (`D:\BTP\blog`)

Interactive technical blog modeled after `easonhuang.dev/blog/llm_inference_engine`, built with **Astro + MDX + React Islands + Tailwind CSS v4 + KaTeX + Shiki**.

## Quick start (PowerShell on Windows)

First, copy the charts from the repo into `public/charts/repo/`:

```powershell
cd D:\BTP\blog
New-Item -ItemType Directory -Force -Path "public\charts\repo" | Out-Null
Copy-Item "..\results\figures\*.png" "public\charts\repo\" -Force
Copy-Item "..\results\figures_paper\*.png" "public\charts\repo\" -Force
```

*(Optional)* Extract the 23 embedded figures from `CHF_research_paper.docx` too:

```powershell
Add-Type -AssemblyName System.IO.Compression.FileSystem
New-Item -ItemType Directory -Force -Path "public\charts\paper" | Out-Null
$zip = [System.IO.Compression.ZipFile]::OpenRead("..\CHF_research_paper.docx")
foreach ($e in $zip.Entries) {
  if ($e.FullName -like "word/media/*.png") {
    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, "public\charts\paper\$([System.IO.Path]::GetFileName($e.FullName))", $true)
  }
}
$zip.Dispose()
```

Then install dependencies and start the dev server (requires Node.js 20+):

```powershell
npm install
npm run dev
```

Open `http://localhost:4321` to preview the blog, including:
- Sunlight (paper-grain) / Moonlight (starry dark) theme toggle
- Left hover-expandable tick-mark Table of Contents
- Tufte right-margin sidenotes (tap-to-open on mobile)
- 4 animated Excalidraw-style SVGs in `public/diagrams/`
- 3 interactive zero-backend React simulators (`ExtrapolationExplorer`, `PhysicsLeashSimulator`, `CoverageMarginExplorer`) + zoomable `BenchmarkCarousel`
- Shiki code blocks with git-style green `+` diffs

## Editing the post

Open `src/content/blog/physics-anchored-chf.mdx` and search for `{/* EDIT HERE:` — every major section has a placeholder comment where you can add your own notes, lab stories, or extra points.

## Deploying (free)

Push this `blog/` folder to GitHub (or connect `D:\BTP` with root directory `blog/`) and deploy to **Cloudflare Workers Static Assets** or **Vercel**.
