"""Offline researcher guidance. Update the relevant topic with workflow UI changes.

Keep these short summaries aligned with implemented controls and the workflow
Markdown documents; do not add future features or copy developer specifications.
Ordinary Python imports also include this content in frozen desktop builds.
"""

HELP_TOPICS = {
    'segmentation': ('Segmentation', """
## Purpose
Find individual DNA origami objects (DNAOs) in an exported AFM image. A candidate
is a segmented object to inspect, not a confirmed molecule or an accepted classification.

## Workflow
1. Open a project and **Register Image** or **Register Folder**. Registration catalogs
   existing PNG/TIF/TIFF files; it does not geometrically align images or import native AFM measurements.
2. Select a registered image. For scientific segmentation, choose **SAM** and open
   **SAM Connection**. Connect to an existing local/remote server, or launch the local
   server where available. Choose CPU or CUDA in that connection setup; inference runs
   on the server, not in the image viewer. CUDA requires a working server GPU setup.
3. Set the scan region and parameters, then **Run Segmentation**. Running again creates
   a new job; confirm the warning about replacing the displayed candidate collection.
4. Inspect candidates by clicking an outline or list row; Previous/Next moves through them.
   Remove incorrect candidates, then continue to [Alignment](help:alignment).

## Controls and parameters
- **Automatic scan region** excludes detected export decorations. **Full image** uses
  every image pixel, including any labels or colorbar. Use it when the whole export is the scan.
- With **SAM2**, set the point grid. With **SAM 3.1**, use **Draw exemplar** to
  drag a box around one representative DNAO. The desktop tries to tighten each
  completed box and keeps the original when the target is unclear. Review the
  outline before running segmentation, or click **Restore original**.
  Press **Escape** to cancel drawing. Use middle-drag or Space+drag to pan while
  drawing. With SAM3, use **Add DNAO** to draw a tight box around a missed object,
  or **Split DNAO** to draw one box around each of the two objects. The application
  selects the matching masks from the full scan. Ambiguous matches are rejected.
- Mask-score, size and overlap filtering use the established application defaults.
  A mask score is not the probability of an intact DNAO. These filters do not train SAM.
- With SAM2, **Add DNAO** starts a temporary preview. Click once inside a missed object, review the
  proposed outline, then Accept or Cancel. **Refine Selection** exposes optional positive
  and negative prompts only when the first outline needs correction.
- With SAM2, **Split DNAO (S)** starts point selection for the selected candidate. Click inside
  the first DNAO, then inside the second. SAM runs after the second click and saves a
  usable pair in place of the original candidate. Use **Escape** or the status-bar
  **Cancel** before saving to keep the original candidate. Inspect the saved outlines.
- **Show all candidates** toggles unselected outlines. **Fit to View** resets zoom/pan.
  The wheel zooms, and dragging pans while zoomed. In point mode use middle-drag or Space+drag.
- **Save Overlay Image As** writes the current saved candidate overlay as PNG; viewer
  selection highlighting and visibility are not scientific changes.

## Results and statuses
Processing runs in the background. A persistent notice explains a failure; **Show Details**
provides diagnostic references. A failed rerun retains the previous completed result.
**Dismiss** hides the notice, not the result. An error icon on the tab indicates an unresolved failure.
Mock results are development data and must not be treated as scientific detections.

## Common problems
If Run is unavailable, select an accessible registered image and wait for current work.
For connection failures, open SAM Connection and check the address, model readiness and
server log. After a timeout, processing may still be running on the server: check it before
resubmitting. If automatic scan-region detection fails, inspect whether Full image is appropriate.
Reload after a saving/display problem before repeating an operation. Reconnecting never starts a run automatically.

## Scientific limitations
SAM masks can miss, merge or split objects and require inspection. Split proposals
are checked against both clicks and the minimum mask area. Each outline must also
cover at least that much of the original candidate on its own. Together they may
add up to one original candidate's worth of area outside its outline. Inspect the
saved outlines to judge whether they follow the two intended structures.
The saved candidate geometry is SAM's largest exterior contour, so disconnected regions
and holes are not represented. Brightness and mask
scores do not identify proteins or establish calibrated AFM height. Only exported image
files are supported. Segmentation alone does not establish yield, chirality or molecular identity.
"""),
    'alignment': ('Alignment', """
## Purpose
Give DNAOs a common orientation so corresponding positions can be compared. This uses
saved segmentation candidates and local CPU processing; SAM and a GPU are not required.

## Workflow
1. Finish candidate inspection in [Segmentation](help:segmentation), then open Alignment.
   Saved alignments load; missing candidates are aligned automatically in the background.
2. Select gallery cells or candidate-list rows and inspect original/aligned previews.
3. Correct uncertain orientations and choose a suitable reference if needed.
4. Continue to [Shape & Binding Sites](help:shape) after checking orientations.

## Controls and parameters
- Automatic alignment combines implemented geometry, body texture and bright-feature
  evidence. It searches rotation with and without reflection, without shape deformation.
  Reflection requires a clear score advantage; the initial 0.03 margin is an unvalidated
  heuristic. Similar alternatives retain orientation uncertainty.
- **Go to Reference** selects and scrolls to the candidate marked **Reference**. It is
  unavailable if the original reference candidate has been removed; its saved anchor remains.
- **Set as Reference** uses a suitable selected candidate's displayed orientation as
  the common anchor. Review its orientation carefully, especially for symmetric DNAOs.
- The individual 90°/180° buttons and numeric correction affect only the selected DNAO.
- **Mirror** flips the selected aligned DNAO left/right about its displayed center.
  Its stored angle reverses and the correction field updates accordingly. **Mirrored** reports the effective state.
  Any manual rotation or mirror preserves the complete orientation on recalculation.
  Corrections save asynchronously; wait for the saved/error message.
  **Reset to automatic** restores both automatic rotation and reflection.
- **Rotate All** rotates the common collection frame while preserving relative
  orientations. It does not rerun alignment.
- **Recalculate All Alignments** recalculates automatic alignments while retaining
  manually chosen orientations. It is different from rotating the whole collection.
- Rotating or mirroring the current reference individually can make its displayed orientation differ
  from the frozen alignment reference. The notice and recalculation choices let you
  adopt the displayed orientation, keep the saved reference, or cancel. Adoption can
  change the common frame and require downstream reference reconciliation.
- **Cancel** stops cancellable processing; an already published result stays saved.

## Results and statuses
**Aligned** means an automatic orientation was calculated. **Adjusted** means an orientation
was manually changed. **Orientation uncertain** means competing or weak orientation evidence
remains; a manual correction does not automatically confirm it. **Not aligned** candidates
do not supply usable poses. Manual corrections persist when
reopening the project; source images and segmentation contours are not rotated in place.

## Common problems
Unavailable reference/rotation controls need a suitable saved alignment. Missing sources
prevent appearance-based previews or processing. Symmetric shapes may admit 180° or other
plausible alternatives: inspect an independent orientation cue. Wait for pending saves
before leaving. A changed reference can make existing shape/binding references outdated.

## Scientific limitations
A bright feature is not automatically a protein. Using bright features to choose polarity
can bias later protein-site results toward those features. A manual orientation correction
alone cannot remove that bias. Automatic quality indicators are not calibrated probabilities.
Geometric reflection does not identify the physical exposed face or establish equivalent
binding-site visibility. Symmetric or weak evidence cannot establish reflection reliably.
"""),
    'shape': ('Shape & Binding Sites', """
## Purpose
Build a consensus DNAO silhouette from saved alignments and mark numbered **expected**
binding positions and **expected apparent particle sizes**. These definitions are not observed proteins.

## Workflow
1. Inspect orientations in [Alignment](help:alignment). A completed segmentation job and
   usable saved alignments are prerequisites for generation.
2. **Generate Average Shape**, inspect it, choose **Snap to Grid** or **Free Placement**,
   place sites, set each **Expected radius**, and **Save Changes**.
3. Export a saved reference if needed, or continue to [Particle Analysis](help:protein).

## Controls and parameters
- The consensus is an aligned polygon silhouette, not an average AFM texture or height map.
  Poor alignments, inconsistent designs or bad candidates can distort it.
- Average-shape generation retains saved contributor selections and its saved consensus
  threshold. New references use the established defaults.
- **Snap to Grid** places a clicked or dragged site at the cell center. **Free Placement**
  uses unsnapped coordinates inside the shape. **Grid** controls spacing and visibility:
  hiding the grid does not disable snapping, and spacing changes do not move existing sites.
- Click to add/select a site; drag to move it. Invalid destinations leave it unchanged;
  Escape cancels a drag. Right-click a site/table row for editing. F2 edits its number,
  Ctrl+E its position, Delete removes it, and Menu/Shift+F10 opens its menu. These shortcuts
  are local to the canvas/table. Numbers can have gaps; renumbering does not change site identity.
- **Expected Particle Size** edits the selected site's radius in source pixels. The circle
  defines the source pixels used for the bright fraction in Particle Analysis. Drag its square boundary handle to resize, or enter an exact
  numeric radius. Escape cancels the gesture; grid snapping affects centers only.
  Every new site starts at 5 pixels; sizes are independent.
- **Save Changes** persists position and radius drafts; **Discard Changes** restores saved values. Changing
  grid spacing does not move existing sites. Wheel zooms; middle-drag or Ctrl-left-drag
  pans. **Fit to View** restores the whole shape.
- **Export Reference** writes the saved numbered schematic PNG and JSON companion.
  Export files are additional outputs, not the authoritative project record.

## Results and statuses
A concise status reports whether the average shape is ready. The prominent
outdated-reference notice means saved input geometry/settings changed. **Save & Recalculate**
explicitly saves approved preferences before generation. Inspect the replacement preview,
repair invalid sites if needed, then **Apply Updated Shape**. Discarding a preview retains
previously saved preferences and the accepted shape. Suggestions are not applied silently.
Earlier-job references can be viewed/exported but are not automatically transferred to a new job.

## Common problems
Outside/hole locations reject sites; use a finer grid or Free mode near an edge.
Fix poor alignments before regenerating a distorted consensus. Unsaved sites cannot be
used for analysis. After a frame change, reconcile and save this reference before running
Particle Analysis. Keep an outdated accepted reference until its replacement is ready.

## Scientific limitations
Small or biased contributor sets can give misleading consensus shapes. A silhouette
contains no calibrated height or protein evidence. Site coordinates remain in the common
source-pixel frame regardless of screen zoom, exported image size or current grid spacing.
"""),
    'protein': ('Particle Analysis', """
## Purpose
Determine binding-site occupancy from independently detected proteins and the saved circular
binding-site ROIs. The Baseline tab also measures the fraction of each footprint that is bright
relative to its own DNAO. Baseline scores are uncalibrated.

## Workflow
1. Save usable [alignments](help:alignment), an accepted [shape and numbered sites](help:shape)
   and the intended circle radii. Inspect uncertain orientations.
2. Open **Protein Detection**, enter the scan size and select **Detect Proteins**. Correct detected
   proteins as needed.
3. Open **Automatic Occupancy** to inspect the occupied and unoccupied sites. Select a table cell
   to highlight its circle and assigned proteins. **Export Occupancy CSV** saves the binary matrix,
   assignment details and provenance. The latest result is saved automatically and updates after
   changes to the saved detections or site geometry.
4. To measure bright-pixel fractions separately, open **Baseline** and select **Run Brightness Baseline**.
   The next run uses the saved geometry and verified source. Select a table cell to see its bright
   count, valid count and coverage. Enable **Show bright pixels** to inspect the counted samples.
   **Export CSV** saves the numerical matrix, detailed counts and JSON provenance.
5. To record independent binary decisions for a saved baseline run, open **Manual Assessment**.
   Click a circle to switch between absent (red, 0) and present (green, 1). Clicks save
   automatically. Each saved run starts with all zeros, including untouched sites.
   **Export Manual CSV** writes the committed binary matrix even if the source is unavailable.
6. **Protein Detection** finds proteins anywhere on the DNAOs, without alignments
   or binding sites. Enter the scan size (width of the scanned area) and select **Detect Proteins**.
   Pixels in the brightest of three Otsu classes, pooled over all DNAOs of the image, are protein;
   touching proteins are split. The tree lists each candidate's proteins with their center and area
   in source pixels; select a row to show that candidate. Click a protein in the image to select it.
   **Remove Protein** (or Delete) removes the selected protein; while **Add Protein** is on, a click
   inside the candidate outline adds an 11 nm disc there. Edits save at once and renumber the
   candidate's proteins; detecting again replaces them. **Export JSON** saves every DNAO contour
   with its proteins' centers and contours, all in source-image pixels.

## Controls and parameters
- For automatic occupancy, each protein is assigned to every site tied for its largest positive
  ROI coverage and to each other site with more than half of its ROI covered. A site with at least
  one assigned protein is occupied. Detections outside all site ROIs are unassigned.
- Occupancy uses the saved scan calibration, protein contours and projected circles. Missing or
  outdated detections require detection again; site and alignment edits reuse existing detections.
- The following brightness controls apply to the Baseline tab.
- Each candidate gets one background plane fitted to its valid body samples with outlier
  rejection. All observed body samples, including protrusions, then enter one Otsu threshold.
  The saved site size affects which pixels are counted. It cannot change the threshold.
- A pixel is bright when its corrected intensity exceeds the threshold. Equality is dark.
  The full circle can include valid samples beyond the contour. The scan boundary, invalid
  pixels, transparent areas, ROI and neighboring candidates limit observation coverage.
- **Scalar intensity** uses native grayscale values. **Rendered luminance** uses weighted
  RGB brightness and depends on the color map. The importer supplies no physical height calibration.
- **Previous/Next Candidate**, table selection and double-clicking a circle navigate saved results.
- Clear **Show overlays** to inspect the image in any tab without outlines, site markers,
  or bright-pixel highlights. Image clicks can change manual assessments only while overlays are visible.
  Zoom, pan and Fit to View only affect the display. The bright-pixel overlay starts switched off.

## Results and statuses
Automatic Occupancy shows 1 for occupied, 0 for unoccupied and — for unavailable. Empty saved
protein lists count as unoccupied, including when a detection threshold could not be calculated.
The baseline table shows four decimals and its CSV shows six. **—** in the table and an empty
CSV cell mean unavailable. Zero means all valid pixels in an adequately observed circle were dark.
At least 90% of the full circle must be valid. A flat corrected body or inadequate plane
fit also leaves the score unavailable. The selected-site text gives the reason.
Orientation uncertainty makes site attribution provisional. Manual reviews remain independent.
The detailed export records counts, coverage, threshold, orientation and reviews. Metadata
includes the background fit, recipe, input snapshot and measured/unavailable summary.

## Common problems
If **Run is disabled**, wait for source inspection and select an accessible image with a
completed job, usable alignments, an accepted shape and at least one saved binding site.
**Reload** checks the source and saved inputs. Changed/missing sources block new analysis,
but saved numerical results remain available and previews can fall back to geometry.
An outdated accepted reference requires acknowledgment for a new baseline run only when its source,
ROI and coordinate frame still match. A changed frame requires reconciliation in Shape &
Binding Sites. Historical/unverifiable export requires acknowledgment of its warnings;
this does not require editing reviews or rerunning detection. Concurrent review changes
require Reload before retrying export. Cancel or failure retains accepted runs.

## Scientific limitations
Each DNAO supplies its own intensity distribution. Even a particle-free DNAO can have
surface variation or noise above its threshold. Equal fractions across DNAOs can correspond
to different absolute intensities. Curvature, tip effects, artifacts, rendering and alignment
can change the ratio. Protein-presence probabilities and binding efficiencies cannot be
inferred from these fractions.
Protein Detection was checked only on one set of color PNG renders (F1 0.90 against blind
labels). It depends on the color map: a compressed or clipped bright end can double the count.
Its areas depend on the threshold and on pixelation and are not physical protein sizes.
"""),
}
