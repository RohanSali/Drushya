# Drushya — AI-Based Scene Reconstruction Development Roadmap

**Project:** Drushya  
**Stage:** Scene Understanding and Simplified 3D World Generation  
**Status:** Planned implementation

---

## 1. Objective

The next stage of Drushya will convert the already-generated, fused multi-camera 3D point cloud into a structured understanding of the observed environment and then use that information to generate a new, simplified 3D world.

The point cloud produced by the existing RGB-D pipeline is the input to this stage. We will combine the outputs from all four cameras and work with the fused reconstruction as a whole. We will **not restart from individual camera feeds or develop a separate one-camera reconstruction before expanding to multiple cameras**.

The camera feeds and RGB-D processing remain part of the existing acquisition pipeline. However, the scene-understanding and world-generation stages in this roadmap consume the fused point cloud and its associated information.

## 2. Overall Processing Flow

```text
                 UNITY SIMULATION
                        |
                Four RGB-D Cameras
                        |
                        v
             Existing Python Pipeline
                        |
                        v
          Per-Camera Point Cloud Generation
                        |
                        v
             Multi-Camera Point Fusion
                        |
                        v
             FUSED 3D POINT CLOUD
                        |
                        v
          Scene Understanding and Analysis
                        |
                        v
            Object / Structure Detection
                        |
                        v
          3D Information and Geometry Extraction
                        |
                        v
           Multi-Observation Association
                        |
                        v
              Structured Scene Model
                        |
                        v
                 World Generation
                        |
                        v
          Simplified, Independent 3D World
```

The fused point cloud is the primary geometric input for the new stage. Any associated point attributes or metadata that are available and useful may also be used. The objective is to infer a scene model from the reconstructed geometry, not to treat the point cloud itself as the final world.

---

# 3. Development Milestones

## Milestone 1 — Scene Representation Foundation

**Goal:** Define how Drushya will represent the objects and structures it understands in the scene.

Before implementing detection or reconstruction algorithms, establish a consistent representation for information extracted from the fused point cloud.

For each identified object or structure, the scene model should be able to represent relevant properties:

| Property | Description |
|---|---|
| Object ID | Unique identifier for an object or structure |
| Class | Semantic category, such as wall, floor, cube or table |
| Position | Estimated 3D position or center |
| Dimensions | Estimated width, height and depth |
| Orientation | Estimated 3D orientation |
| Color | Representative, preferably uniform, object color |
| Confidence | Confidence in the inferred object or property |
| Geometry reference | Geometric evidence or points associated with the object |
| Relationships | Relevant spatial relationships with other scene elements |

The exact schema can evolve as implementation requirements become clearer. It should support individual objects and larger structural elements, such as room boundaries.

**Expected deliverable:** A defined scene representation format that later milestones can produce and consume.

## Milestone 2 — Object and Structure Detection

**Goal:** Identify meaningful objects and structural elements in the fused point cloud.

The system should move beyond treating the reconstruction as an unlabelled collection of points. It should identify meaningful regions and determine what they may represent.

Areas to investigate:

- 3D point-cloud segmentation.
- Plane detection for walls, floors and other planar structures.
- Clustering of spatially connected points.
- Geometric primitive detection.
- Object classification.
- Learning-based 3D detection methods, where they provide a clear benefit.

Potential structures and objects include walls, floors, cubes, cuboids, tables, furniture and other objects introduced into the Unity environment.

AI-based methods can be considered alongside classical geometric methods. Not every detection problem needs a neural network; for example, plane fitting may be more suitable for identifying a wall.

**Expected deliverable:** Detected scene regions with preliminary labels or classes, derived from the fused point cloud.

## Milestone 3 — 3D Information and Geometry Extraction

**Goal:** Estimate useful object properties from the detected point-cloud regions.

For each detected object or structure, extract the information required to represent it independently in a simplified 3D scene.

This may include:

- 3D center or position.
- Width, height and depth.
- Orientation.
- Geometric shape or suitable primitive.
- Representative color.
- Confidence or quality indicators.
- Supporting point-cloud region.

Potential techniques to investigate:

- Point-cloud filtering and segmentation.
- RANSAC and plane fitting.
- Axis-aligned and oriented bounding boxes.
- Principal Component Analysis (PCA) for orientation estimation.
- Geometric measurements and primitive fitting.
- Color aggregation over the points belonging to an object.

The aim is not to preserve every point or surface detail. It is to estimate a compact and useful description of each scene element.

**Expected deliverable:** Structured 3D observations containing estimated properties for detected objects and structures.

## Milestone 4 — Multi-Observation Association and Scene Consolidation

**Goal:** Consolidate detected regions and object observations into one consistent scene description.

Because the fused point cloud is produced using all four cameras, scene understanding begins with the combined reconstruction. Nevertheless, overlapping observations, fragmented regions and imperfect geometry may still cause duplicate or inconsistent detections.

This milestone will investigate how to:

- Identify regions that belong to the same physical object.
- Merge fragmented detections.
- Resolve duplicate object hypotheses.
- Reconcile inconsistent position, dimensions and orientation estimates.
- Use confidence and geometric consistency when combining estimates.
- Preserve relationships between objects and structural elements.

The result should represent one physical object once, even if its geometry is supported by observations from multiple cameras.

**Expected deliverable:** A consolidated scene model containing unique objects and structures with reconciled properties.

## Milestone 5 — Scene Representation and Simplified World Generation

**Goal:** Generate a new 3D environment using the structured scene model.

The scene model will act as the input to a separate world-generation component. This component should create new 3D geometry using estimated object properties rather than simply displaying or copying the fused point cloud.

Examples:

| Scene element | Possible simplified representation |
|---|---|
| Wall | Plane or rectangular cuboid |
| Floor | Plane or thin cuboid |
| Cube | Cuboid with estimated dimensions |
| Table | Tabletop and supporting structures |
| Other objects | Suitable simplified geometric primitives or models |

The generated world should aim for correct relative positioning, reasonable dimensions and proportions, correct orientation, representative object colors, simpler geometry than the source point cloud, and consistent spatial relationships.

The generated environment is an independent reconstruction. It is not expected to reproduce every surface detail in the original Unity scene.

Open3D may be used for early geometry generation and visualization. Unity can be considered as a later or alternative viewer for the generated environment.

**Expected deliverable:** A simplified 3D world generated from the structured scene model, independently of the original point-cloud visualization.

## Milestone 6 — Evaluation and Continuous Reconstruction

**Goal:** Evaluate reconstruction quality and connect the complete process into a continuously updating pipeline.

Once the individual capabilities work, integrate them so updated fused point clouds can be processed and the reconstructed scene can be refreshed.

Evaluation should use the known Unity scene as ground truth wherever possible.

| Metric | What it evaluates |
|---|---|
| Position error | Difference between estimated and actual object positions |
| Dimension error | Difference between estimated and actual dimensions |
| Orientation error | Difference between estimated and actual orientation |
| Detection precision | Proportion of detected objects that are correct |
| Detection recall | Proportion of actual objects that are detected |
| Reconstruction completeness | How much of the relevant scene is represented |
| Processing latency | Time required to process and update the reconstruction |

The Unity scene's actual object transforms, dimensions, classes and colors can be used to generate test labels and evaluate results. They must not be passed into the runtime reconstruction process as shortcuts; the runtime system must infer the scene from the fused point cloud.

The continuous pipeline should also consider processing time per update, avoiding unnecessary regeneration when the scene has not changed, handling missing or noisy regions, maintaining stable object identities across updates, and updating changed objects without introducing duplicates.

**Expected deliverable:** An integrated scene-understanding and world-generation pipeline with measurable reconstruction quality and repeatable evaluation.

---

# 4. Suggested Technology and Concept Areas

These are technologies and concepts to investigate, not mandatory final choices.

| Area | Technologies / concepts to explore |
|---|---|
| Point-cloud processing | Open3D |
| 3D segmentation and clustering | DBSCAN, connected-region analysis, point-cloud segmentation |
| Structural detection | RANSAC, plane fitting, geometric primitives |
| Object detection | 3D object-detection approaches |
| Object classification | Classical features and learning-based classification |
| Geometry estimation | Bounding boxes, PCA, primitive fitting |
| Color estimation | RGB aggregation and representative-color estimation |
| Scene association | Spatial matching, geometric consistency, clustering |
| Scene representation | Structured JSON, object models, scene graphs |
| World generation | Open3D geometry, procedural 3D generation, Unity |
| Evaluation | Ground-truth comparison and geometric error metrics |

Technology selection should follow experiments and measured results. Avoid adding a model or framework unless it solves a specific problem in the pipeline.

---

# 5. Testing Strategy and Ground Truth

Drushya is being developed in a controlled Unity environment. This provides access to ground-truth information that can be used to evaluate the system.

The development environment should gradually introduce more challenging scenes:

1. Four walls and a floor.
2. A single cube.
3. Multiple cubes at different positions.
4. Objects with different dimensions.
5. A table or other compound objects.
6. Objects with similar colors.
7. Partial occlusion between objects.
8. More complex arrangements and additional object types.

For each test scene, compare the generated scene model and reconstructed world against the actual Unity scene.

Ground-truth information is for testing, evaluation and optional dataset preparation. It must remain separate from the runtime input used to reconstruct the scene.

---

# 6. Architectural Principles

1. **Start with all cameras combined.** The input to this stage is the existing fused multi-camera point cloud, not an isolated camera feed.
2. **Use the point cloud as evidence.** It provides geometric information from which the system infers the scene.
3. **Do not use the point cloud as the final world.** The objective is to generate a new, simplified 3D environment.
4. **Combine AI with geometry.** Use learned methods for tasks that benefit from learning and mathematical methods for tasks that can be solved reliably through geometry.
5. **Keep modules independently testable.** Detection, estimation, association, scene modelling and world generation should have clear responsibilities.
6. **Validate against Unity ground truth.** Measure accuracy rather than relying only on visual appearance.
7. **Build incrementally.** Complete and test each capability before integrating the next one into the full pipeline.
8. **Preserve real-time feasibility.** Consider processing cost and update frequency as the system grows.

---

# 7. What We Are Ultimately Achieving

Drushya is evolving from a system that combines four RGB-D camera observations into a 3D point cloud into a system that can **understand the geometry and objects represented by that point cloud and independently rebuild a simplified version of the environment**.

In short:

**Observe → Fuse → Understand → Describe → Reconstruct**

The fused point cloud is the starting evidence for scene understanding. The system identifies structures and objects, estimates their properties, consolidates them into a structured scene description, and uses that description to generate a new 3D world.

The intended result is not a pixel-perfect or point-for-point copy of the original environment. It is a simpler, more structured reconstruction with useful object identities, positions, dimensions, orientations and representative colors.
