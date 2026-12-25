# AstraSpeed

[Open the site](https://astraspeed.github.io/) · [YouTube](https://youtube.com/@AstraSpeed) · [X](https://x.com/astraspeed)

Use Node 24. Run `npm ci` and `npm run dev` for local development. Run `npm run build` for static output. GitHub Actions publishes main to Pages.

Edit lessons in src/content. For a new problem add a Markdown file with the same frontmatter fields, a public thumbnail named after the slug, and a runnable Python file in public. Add its matching interactive logic in src/trace.js and template in src/pages/lessons/[slug].astro.
