import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'

const source = 'node_modules/@playcanvas/supersplat-viewer/public'
const target = 'public/viewer'
mkdirSync(target, { recursive: true })
copyFileSync(`${source}/index.js`, `${target}/index.js`)

// Only theme the viewer controls. Keep the rendered scene and its colours intact.
const controls = `
#controlsWrap, #settingsPanel, #loadingWrap { filter: grayscale(1); }
#controlsWrap > #timelineContainer > #handle {
    background: #181818;
    border-color: white;
    box-shadow: 0 1px 4px rgb(0 0 0 / 35%);
}
`
writeFileSync(`${target}/index.css`, readFileSync(`${source}/index.css`, 'utf8') + controls)

// The SDK assumes COLMAP's Y-down transform. LOD files are already pre-rotated
// by export_viewer_lod.py. Apply our coordinate convention only to direct PLYs.
const html = readFileSync(`${source}/index.html`, 'utf8')
const entry = 'const viewer = await main(canvas, settingsJson, config);'
if (!html.includes(entry)) throw new Error('SuperSplat viewer startup changed. Check the PLY orientation adapter.')
const adapter = `
                const axis = new URL(location.href).searchParams.get('modelUp');
                if (axis) {
                    const root = viewer.global.app.root;
                    const orient = entity => {
                        if (!entity?.gsplat) return;
                        entity.setLocalEulerAngles(axis === 'Z' ? -90 : 0, 0, 0);
                        root.off('childinsert', orient);
                    };
                    root.on('childinsert', orient);
                    orient(root.findByName('gsplat'));
                }
`
writeFileSync(`${target}/index.html`, html.replace(entry, entry + adapter))
