# What actually breaks when you scan objects with an iPhone LiDAR

I spent a couple of days building a small dataset of household objects scanned
with an iPhone. The plan was simple: walk the phone around each object, fuse the
frames into a clean model, package it up. Most of that time went into figuring
out why the first several attempts didn't work. This is a writeup of the five
things that tripped me up, roughly in the order they cost me the most time, with
the numbers to back each one up.

## Setup

The hardware is an iPhone 13 Pro and the [Stray Scanner](https://apps.apple.com/app/stray-scanner/id1557051662)
app, feeding a small pipeline that turns the exports into posed RGB-D sequences.
For each recording Stray Scanner gives you an H.264 colour video at 1920×1440,
ARKit `sceneDepth` maps at 256×192, a per-pixel confidence map, a per-frame
odometry record, and IMU. The goal was a handful of household objects, each
captured as a full handheld orbit, with camera poses good enough to fuse into a
metric model. I captured seven objects. Four made it into the dataset. Every
number below is measured, and I've described the tooling well enough that you
can reproduce it.

## 1. Stray Scanner poses already use OpenCV axes, and the textbook flip fails silently

I got this one wrong, and it took a particular kind of capture to notice.

ARKit uses the OpenGL camera convention: `+X` right, `+Y` up, `+Z` backward, so
the camera looks down its own `-Z`. OpenCV and Open3D go the other way: `+X`
right, `+Y` down, `+Z` forward. The standard fix is to right-multiply the
camera-to-world matrix by `S = diag(1, -1, -1, 1)`, and that's what every
reference tells you to do with an ARKit pose. So that's what I did.

The problem is that Stray Scanner has already done it. The pose in its
`odometry.csv` is camera-to-world in OpenCV-style axes. Apply the flip on top of
that and you project every camera's depth backward.

What makes this nasty is how it fails. Nothing throws. Fusion runs to
completion, the mesh has a sensible triangle count, and the whole scene comes
out about the right physical size. But what you actually get is a hollow shell.
Every camera drops its points behind itself, so the geometry forms a rind around
the outside of the camera path with a hole in the middle where the object should
be. On my first orbit capture the fused cloud spanned 1.31 × 0.86 × 1.62 m, and
the nearest point to the centre of the camera orbit was 0.236 m away. There was
nothing at all where the object had been.

### How to test it on your own data

Don't try to eyeball a mesh for this. Score the candidate conventions directly.
Take pairs of frames a short baseline apart, unproject both depth maps into world
coordinates under each candidate, and measure the median nearest-neighbour
distance between the two point clouds. If the convention is right, the two views
land on the same physical surface. If it's wrong, they drift apart. Here's what
that looks like on a 360° orbit of a stationary object, using 14 pairs at
8-frame baselines:

| interpretation of the pose | cross-view agreement | points within 15 cm of orbit centre |
|---|---|---|
| **`T` as-is (no flip)** | **2.8 mm** | **10.5%** |
| `inv(T) @ S` | 3.9 mm | 9.3% |
| `T @ S` (the textbook flip) | 6.2 mm | **0.0%** |
| `inv(T)` | 6.5 mm | 4.4% |

The last column is the giveaway. The right convention puts material where the
cameras were pointed. The flip puts nothing there at all.

Once I had it right, I rendered the fused mesh from a real camera pose and laid
it over that frame's photo. Everything lined up to the pixel: keyboard, desk
edge, wall. That reprojection check is worth setting up early. It's the cheapest
way to be sure your poses are correct.

## 2. Rotating the object in your hand can't work, and you can spot it in seconds

My first real capture was a remote control. I held it in one hand and turned it
in front of a mostly stationary phone, which felt reasonable at the time, since
you do see every side of the thing. It's completely unusable.

Pose-based fusion assumes a static scene and a moving camera. ARKit's
visual-inertial odometry is tracking where the phone is, not where the object
is. Move the object in world coordinates and every frame drops it somewhere
different. Fusion reconstructs the one thing that stayed put, the background, and
turns the object into a smear. That capture gave me a 0.66 × 0.66 × 0.88 m blob
of desk and keyboard, with no recoverable 12 cm remote anywhere in it.

The fix is obvious: set the object down and walk around it. The interesting part
is detecting the mistake automatically, because you genuinely can't tell from
thumbnails.

The tempting metric is wrong. Path length tells you nothing here. Pose jitter
across 1775 frames reported 0.92 m of camera travel for a phone that never left
a ball 4 cm across. Azimuth coverage is misleading too: that same capture scored
300° out of 360°, because jitter around a nearly fixed point still sprays across
the angular bins.

What actually works is the orbit radius relative to the working distance:

```
ratio = mean(distance from each camera to the mean camera position) / median scene depth
```

A genuine orbit around an object at distance D sweeps the camera through
positions spanning roughly plus or minus D, so the ratio comes out near 1. A
phone held still while the object turns gives a ratio near 0 no matter how long
you record.

| capture | ratio | verdict |
|---|---|---|
| object turned in hand | **0.25** | unusable |
| genuine orbits (four objects) | 0.47 to 0.70 | fine |

Screening on a ratio below 0.3 plus a total rotation under 45° catches it right
away. While you're at it, check the distance to the nearest subject rather than
the median depth of the whole scene. One of my captures passed on a 0.279 m scene
median while the object itself sat at 0.16 m, which is well inside the range
where ARKit's depth gets unreliable.

## 3. There's a working-range floor around 15 cm

ARKit's `sceneDepth` isn't a raw sensor readout. It's a smoothed, inpainted
256×192 map, and its edge blur is roughly constant in absolute terms, on the
order of 0.5 to 1 cm at these working distances. The consequence catches people
out: relative error grows as objects shrink.

Here's each reconstruction's longest rigid dimension measured against a physical
measurement of the same dimension:

| object | longest dimension | error |
|---|---|---|
| dumbbell (chrome bar) | 53.1 cm | -5.0% |
| air purifier | 34.3 cm | -3.4% |
| glasses case | 17.1 cm | -3.8% |
| supplement tub | 15.4 cm | +2.7% |
| small container | **10.6 cm** | **+17.8%** |

Everything at 15 cm and up stays inside plus or minus 5%. The 9 cm object blows
straight through it. Nothing went wrong in that capture, which screened clean
with full 360° coverage and 92% high-confidence depth. It's just that a fixed
1 to 2 cm of inflation is a fifth of a 9 cm object and a thirtieth of a 53 cm
one.

Notice the sign flip too. Big objects read short, small ones read long. There
are two mechanisms working against each other: dropout that removes material at
specular edges, and smoothing that adds material everywhere, and they win at
opposite ends of the size range. Don't try to model this as a constant scale
offset and correct for it. It isn't one.

The practical rule I'd give: for object scanning at 0.4 to 0.75 m, treat 15 cm
as the lower bound. Below that, get much closer or use a different sensor. Watch
the other wall too, at about 0.25 m, below which ARKit depth degrades and small
objects smooth into whatever they're sitting on.

## 4. Three ways material and shape defeat it

I threw out three of the seven objects after processing. None of them failed for
capture-technique reasons. All three screened clean with full coverage and high
confidence. They failed on what they were made of and what shape they were.

The first was a spray bottle: glossy plastic over translucent blue liquid, sitting
on a glossy hardwood floor. LiDAR partly sees through it. It fused into a
featureless blob, the trigger handle vanished completely, and the shiny floor
scattered fragments across the scene.

The second was a paperback book. Thin, flat, sharp-edged, dark cover. At 256×192,
with the smoothing on top, the edges of a 2 to 3 cm slab just aren't resolvable
at 0.46 m. It came out as a rounded lump measuring 13.4 × 12.9 × 4.3 cm, which is
nearly square and far too thick for what it is.

The third was simply too small: the 9 cm container from the previous section.

### Worth a closer look: the chrome dumbbell

The one specular object I kept is the useful one, because it shows the mechanism
cleanly instead of catastrophically. The dumbbell is a chrome-plated bar with
dark end caps. It has the largest error in the published set at -5.0%, and that
error isn't spread across the object. It's concentrated at the two tips, where
the chrome returns no usable depth and the reconstruction just stops short of the
real end.

The tell that this is a material effect and not a scale problem is that the matte
objects don't share it. The supplement tub reads +2.7%, the other direction
entirely. A real scale error would push every object the same way. This doesn't.

Keep at least one object like this in a dataset. A set made only of things the
sensor handles well oversells what the sensor can do.

## 5. Intrinsics drift within a single capture, and it matters

The `camera_matrix.csv` in a Stray export hands you one 3×3 intrinsic matrix,
and it's tempting to reuse it for every frame. But the export also carries
per-frame `fx, fy, cx, cy` in `odometry.csv`. (The format has 15 columns, by the
way, not the 9 you might guess.) Those values aren't constant, because autofocus
is moving the lens:

| capture | per-frame `fx` range | spread |
|---|---|---|
| A | 1492.17 to 1530.09 | 2.50% |
| B | 1434.83 to 1488.72 | 3.73% |
| C | 1433.00 to 1461.62 | 1.68% |

The static matrix sits right around the mean of the per-frame values, within
0.01% in one of my captures. So reusing it isn't a disaster, and that's exactly
why it's easy to overlook. But a 2 to 3% focal-length error on a frame at the
extreme of the range is a real reprojection error. It shows up as blur in fusion
and as systematic bias in anything doing photometric optimisation. The per-frame
values cost nothing to use, so use them.

Two format details in the same spirit, since both are easy to get wrong. Depth
is uint16 millimetres, with `0` meaning no return. And the colour frame is
exactly 7.5 times the depth resolution and shares its optical axis, so lining
them up is a plain intrinsic rescale, not a homography.

## Measuring reconstructions is harder than it looks

Most of this article rests on those error figures, so it's worth saying how I
got them, because two things nearly wrecked them.

Isolating the object isn't unique. To measure it you have to separate it from
whatever it's sitting on, and how hard you push on that separation moves the
measured dimension by around 1 to 2%. That uncertainty stacks on top of the
sensor's own error, so I report it rather than pretend the number is cleaner than
it is.

Pulling the support plane with RANSAC also breaks on boxy objects. A box is made
of nothing but planes, so RANSAC happily latches onto one of the box's own faces
and deletes it. Fitting the plane only from points well outside the object's
footprint avoids that.

The worse trap was reproducibility. Open3D's `segment_plane` is RANSAC, and in
version 0.19 it takes no seed. Run the identical command twice on the same object
and you get different sizes. On one small object it flipped between 15.4 and
17.6 cm, a 14% swing, which is wider than the plus or minus 5% tolerance the
number was being judged against. Big clean objects weren't affected, which is why
three objects never showed it and the fourth did. The fix was to drop RANSAC
altogether. The world frame is gravity-aligned, so the support surface is
horizontal, and I can locate it deterministically as the densest band of outer
points along the vertical axis and then least-squares fit it. Identical runs now
give identical numbers.

One more thing: you can check metric scale without a ruler. Hold the camera
trajectory at its true metres, since ARKit anchors it with visual-inertial
odometry against gravity, and sweep a multiplier across the depth values,
measuring cross-view agreement at each step. The minimum lands at the true scale:

| depth multiplier | cross-view disagreement |
|---|---|
| 0.70 | 17.7 mm |
| 0.90 | 8.3 mm |
| **1.00** | **7.2 mm** |
| 1.10 | 9.4 mm |
| 1.30 | 17.3 mm |

A clean, symmetric minimum at 1.00 confirms the millimetre reading with no
physical reference at all. It's worth doing even when you do have a tape measure,
because phone measuring apps run on the same LiDAR stack as the capture and can't
independently confirm ARKit's own scale.

## What I'm not claiming

This is one setup, not a verdict on consumer LiDAR in general.

- One device, one app, one moment in time. An iPhone 13 Pro running one version
  of Stray Scanner in July 2026. ARKit's depth pipeline shifts between iOS
  releases, and the pose-convention finding especially is a statement about what
  Stray Scanner writes, not about ARKit itself. Other apps may differ.
- Four objects published, seven captured. The size floor rests on a handful of
  objects. 15 cm is where the line fell in my data, not a measured constant. The
  direction of the effect is solid; the exact number isn't.
- The measurement reference is imperfect. I measured dimensions by hand, some of
  them with a LiDAR-based phone app that shares a sensing modality with the
  capture. The depth-multiplier sweep is the only genuinely independent scale
  check here.
- One operator, one household, a few lighting conditions. Nothing here says
  anything about outdoors, mixed illumination, or a different capture technique.
- The published objects are a filtered sample. I dropped three of seven for poor
  reconstruction, so any accuracy number computed on the released set is an
  optimistic bound, not a typical case.

## The dataset

The four survivors are out as a pilot dataset under CC-BY-4.0: 1,019 frames
across a dumbbell, a supplement tub, an air purifier, and a glasses case,
spanning 15 to 53 cm. Each object ships with full-resolution colour, uint16
millimetre depth, ARKit confidence maps, per-frame poses and per-frame
intrinsics, IMU, fused geometry, and a checksum manifest, plus a datasheet that
lays out the exclusions and limitations above.

It is not a training set, and I want to be blunt about that: four objects is
nowhere near what a data-driven model needs. It's meant for per-scene
reconstruction and novel-view synthesis, for checking RGB-D loaders and ingest
pipelines against conventions that were worked out empirically instead of
assumed, and for depth super-resolution and completion, where each frame pairs a
1920×1440 colour image with a 256×192 depth map and confidence mask from the same
optical axis.

> **Dataset:** iPhone LiDAR 360° Object Scans (pilot v0.1.0).
> DOI: [10.5281/zenodo.21499802](https://doi.org/10.5281/zenodo.21499802)
> (this concept DOI always resolves to the latest version; this specific pilot
> release is [10.5281/zenodo.21499803](https://doi.org/10.5281/zenodo.21499803))

If you're building something similar, the two things I'd set up first are the
convention test in section 1 and the capture screen in section 2. Between them
they'd have saved me most of the time this took.
