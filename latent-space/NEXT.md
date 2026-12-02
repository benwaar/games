# Next — When Revisiting

No active sprint. The project is feature-complete for now. Pick up from here when:

## Corpus growth

- Run `npm run gaps` to check for new orphan explainers from other projects
- Run `npm run update -- --stale 90` to find entries worth refreshing
- Use `npm run search` + `npm run condense` to add new topics

## GNN improvements

- Re-run experiments after corpus grows past 100+ nodes
- Try text features (concept title/summary embeddings) for classification
- Temporal GNN on the date-ordered timeline

## Deploy

- Merge `feature/no-ticket-latent-space` to main
- GitHub Pages workflow deploys automatically to `benwaar.github.io/games/latent-space/`
- Link from music repo README
