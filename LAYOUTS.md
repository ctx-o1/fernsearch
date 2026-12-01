# Gallery layouts

Composition is the default. Press `L` or use the layout control to switch between
composition and fixed grid. Home and search remember their image layouts
separately. The Atlas switch in the header opens the map independently; switching
it off returns to the image layout without replacing the home sample or search
results.

| Layout | Desktop | Mobile | Behavior |
|---|---:|---:|---|
| Composition | Home/text: 12; image search: 8 + query | Home: 9; text: 8; image search: 3 + query | Search results paginate |
| Atlas | All projected assets | All loaded search results | PCA-projected CLIP space; drag to orbit and scroll or use controls to travel |
| Fixed grid | Home: 6 × 4 (24 tiles); search: 6-column continuous grid | Home: 2 × 4 (8 tiles); search: 2-column continuous grid | Home stays bounded; search results scroll continuously to the end with lazy loading (no pagination) |

Home draws a fresh random sample of up to 48 photos when opened or refreshed with
`R`. The sample respects the selected folder and subfolder. Switching image layouts
or visiting Atlas keeps that sample. Home does not build an Atlas projection until
the Atlas switch is enabled.

Home Atlas maps the complete indexed library in progressive 2,000-image pages. Large libraries fit the projection from a deterministic representative sample, then project every asset into that shared space without hard coordinate clipping. Color-coded numbered regions come from cosine clustering in the original CLIP space; the atlas intentionally draws no pairwise relationship lines. Text and image searches request up to 200 results; enabling Atlas loads their global coordinates without replacing or reordering the results. The atlas keeps interaction responsive with demand-loaded thumbnails, depth-aware culling, a bounded cache, capped pixel density, and requestAnimationFrame rendering.

Folder and subfolder selectors live in the Library drawer. The folder selector
filters browsing and the library map to a saved root. Subfolder views
include descendants and keep the same global coordinates; changing folders does
not fit a new projection. Visible region counts reflect the selected subset.
Text and image search are scoped to the saved root, including when a subfolder
view is selected. Refresh/rebuild/remove actions apply to the saved root.
