# Qualitative examples (E8)

Each block lists the image id, two reference captions, predictions of the systems and per-image CIDEr (same scorer as the main evaluation).


## UCM

### LoRA win (largest LoRA − full gap) — `ucm_test_00072`

- **Ref 1:** Lots of boats docked in lines at the harbor .
- **Ref 2:** Lots of boats docked in lines at the harbor and the boats are closed to each other .
- **zero-shot** (CIDEr 0.05): a large body of water next to a large body of water
- **linear** (CIDEr 0.54): lots of boats docked neatly at the harbor and the boats are closed to each other in the harbor and the boats are closed to each other
- **LoRA A+B** (CIDEr 1.66): lots of boats docked in lines at the harbor and the boats are closed to each other the boats are closed to each other
- **LoRA A+B+C+D** (CIDEr 5.67): lots of boats docked in lines at the harbor and the boats are closed to each other
- **full FT** (CIDEr 3.06): many boats docked neatly at the harbor and the water is deep blue.

### LoRA loss (largest full − LoRA gap) — `ucm_test_00050`

- **Ref 1:** There are some straight freeways with cars on the roads .
- **Ref 2:** Some freeways parallel forward with some cars on the roads .
- **zero-shot** (CIDEr 0.12): an aerial view of a road with cars and trucks
- **linear** (CIDEr 0.02): two straight freeways closed to each other with some cars on the roads closed to each other with some cars on the roads closed to each other
- **LoRA A+B** (CIDEr 0.00): an overpass with a road go across another roads diagonally with some cars on the roads _ _ _ _ _ _ _ _ _ _
- **LoRA A+B+C+D** (CIDEr 0.71): there are two straight freeways closed to each other and some cars on the roads
- **full FT** (CIDEr 6.11): there are some freeways parallel forward with some plants beside them.

### Repetitive output: linear probe — `ucm_test_00011`

- **Ref 1:** There is a piece of farmland .
- **Ref 2:** There is a piece of cropland .
- **zero-shot** (CIDEr 0.04): a close up view of a grey fabric
- **linear** (CIDEr 0.02): it is a piece of cropland it is a piece of cropland it is a piece of cropland it is a piece of cropland
- **LoRA A+B** (CIDEr 0.00): there is a piece of cropland and it is a patch of land and a piece of land is on the ground a piece of land is
- **LoRA A+B+C+D** (CIDEr 4.37): it is a piece of cropland
- **full FT** (CIDEr 5.02): there is a piece of farmland.

### Repetitive output: LoRA A+B — `ucm_test_00165`

- **Ref 1:** This is a dense forest with lots of plants .
- **Ref 2:** This is a dense forest with green plants and dotted with some dark green trees .
- **zero-shot** (CIDEr 1.02): a green forest with lots of trees in the background
- **linear** (CIDEr 0.06): there are lots of dark green plants in the dense forest in the dense forest lots of dark green plants in the dense forest in the dense forest
- **LoRA A+B** (CIDEr 0.15): lots of dark green trees in the dense forest lots of dark green trees in the dense forest lots of dark green in the dense
- **LoRA A+B+C+D** (CIDEr 1.22): this is a dense forest with lots of green trees and a road goes through this area
- **full FT** (CIDEr 2.42): there are lots of dark green plants in the dense forest.

### Lowest full-FT score — `ucm_test_00122`

- **Ref 1:** There is a piece of farmland .
- **Ref 2:** There is a piece of cropland .
- **zero-shot** (CIDEr 0.04): an aerial view of a parking lot
- **linear** (CIDEr 0.00): two straight freeways closed to each other with some cars on the roads diagonally with some cars on the roads diagonally with some cars on
- **LoRA A+B** (CIDEr 0.00): an overpass with a road go across another roads diagonally with some cars on the roads
- **LoRA A+B+C+D** (CIDEr 0.00): an overpass with a road go across another roads diagonally with some cars on the roads
- **full FT** (CIDEr 0.00): an overpass with a road go across another roads diagonally with some cars on the roads.


## SYDNEY

### LoRA win (largest LoRA − full gap) — `sydney_test_00611`

- **Ref 1:** Some curving runways with some marking lines on it while some lawns beside .
- **Ref 2:** There are some marking lines on the runways while some lawns beside .
- **zero-shot** (CIDEr 0.00): an aerial view of a road with multiple lanes
- **linear** (CIDEr 0.58): a road with many white lines on it
- **LoRA A+B** (CIDEr 0.80): a curved highway with some marking lines on it while some plants on the roadside roadsides go through this area illustration illustration
- **LoRA A+B+C+D** (CIDEr 4.65): there are some marking lines on the runways while some lawns beside person
- **full FT** (CIDEr 1.31): there are some marking lines in the straight runway while some lawns in the lower right corner.

### LoRA loss (largest full − LoRA gap) — `sydney_test_00312`

- **Ref 1:** A meadow with some green bushes on it while a highway passed by .
- **Ref 2:** There is a meadow with scattered bushes and some houses on it .
- **zero-shot** (CIDEr 0.03): an aerial view of a road and a field
- **linear** (CIDEr 0.52): a residential area with some houses and some roads
- **LoRA A+B** (CIDEr 0.91): there are some green bushes on the roadside with some roads go through this area while some lawns beside
- **LoRA A+B+C+D** (CIDEr 0.61): there are some green bushes and white bunkers on the meadow while a highway and some roads go through this area person
- **full FT** (CIDEr 2.93): some green bushes and white bunkers on the meadow while a highway passed by.

### Repetitive output: linear probe — `sydney_test_00233`

- **Ref 1:** A residential area with many houses arranged neatly .
- **Ref 2:** Many houses arranged densely and divided into rectangles by some roads .
- **zero-shot** (CIDEr 0.00): an aerial view of a small town
- **linear** (CIDEr 0.40): a residential area with some houses and some houses
- **LoRA A+B** (CIDEr 0.59): a residential area with houses arranged neatly and some roads go through this area go through this area
- **LoRA A+B+C+D** (CIDEr 4.07): a residential area with many houses arranged neatly and divided into rectangles by some roadsssee
- **full FT** (CIDEr 5.90): a residential area with many houses arranged neatly and divided into rectangles by some roads.

### Repetitive output: LoRA A+B — `sydney_test_00444`

- **Ref 1:** This is a part of deep green sparkling sea .
- **Ref 2:** A part of ocean with deep green waters .
- **zero-shot** (CIDEr 0.12): a close up of a green leather background
- **linear** (CIDEr 0.11): a dark green background with some white spots
- **LoRA A+B** (CIDEr 0.34): this is a part of ocean with deep green sparkling waters this is a part of ocean with deep green sparkling waters
- **LoRA A+B+C+D** (CIDEr 4.30): this is a part of ocean with deep green sparkling water
- **full FT** (CIDEr 1.56): this is a part of ocean with deep green water shining in the lower right corner.

### Lowest full-FT score — `sydney_test_00357`

- **Ref 1:** There are some algae on the river with some plants and lawn beside .
- **Ref 2:** Some algae float on the waters with some plants beside .
- **zero-shot** (CIDEr 0.00): an aerial view of a park with trees and grass
- **linear** (CIDEr 0.07): a green area with some trees and some bushes
- **LoRA A+B** (CIDEr 0.64): this is a part of lawn with some plants on it while some lawns beside him
- **LoRA A+B+C+D** (CIDEr 0.08): a meadow with some green bushes and white bunkers on it while a road and some roads go through this areassee
- **full FT** (CIDEr 0.08): a meadow with some green bushes and curved paths go through this area.


## RSICD

### LoRA win (largest LoRA − full gap) — `rsicd_test_00995`

- **Ref 1:** there is a spindle shaped viaduct with many cars .
- **Ref 2:** there is a spindle shaped viaduct with many cars .
- **zero-shot** (CIDEr 0.01): an aerial view of a city with lots of buildings
- **linear** (CIDEr 0.01): many cars are in a parking lot near some green trees and several buildings are in two sides of a road with a parking lot in front of
- **LoRA A+B** (CIDEr 0.00): many cars are on a viaduct with some buildings in two sides of it and some green trees in two sides of it with a river in two sides of
- **LoRA A+B+C+D** (CIDEr 2.51): some buildings are near a viaduct with many cars
- **full FT** (CIDEr 0.27): many cars were running on the overpass.

### LoRA loss (largest full − LoRA gap) — `rsicd_test_01039`

- **Ref 1:** the football field and its stands make up a circle .
- **Ref 2:** a large playground is surrounded by green trees and roads .
- **zero-shot** (CIDEr 0.02): a view of a baseball field from above
- **linear** (CIDEr 0.00): some buildings are near a road with many green trees in the middle of the road is a road with many green trees in the middle of the
- **LoRA A+B** (CIDEr 0.01): a playground is surrounded by some green trees and several buildings with two basketball fields in it and two basketball fields with two basketball fields next to them
- **LoRA A+B+C+D** (CIDEr 0.32): a playground is semisurrounded by many buildings and several basketball fields and tennis courts
- **full FT** (CIDEr 4.50): a large playground is next to a road.

### Repetitive output: linear probe — `rsicd_test_01057`

- **Ref 1:** the playground with yellowish turf is located beside the river and there is a treelined path .
- **Ref 2:** a playground is between basketball fields and a river .
- **zero-shot** (CIDEr 0.00): an aerial view of a field with rows of rows of rows of rows of rows of rows of rows of rows of rows of rows of rows
- **linear** (CIDEr 0.00): a row of rows of rows of rows of rows of rows of rows of rows of rows of rows of rows of rows of rows of rows
- **LoRA A+B** (CIDEr 0.00): a baseball field is next to a piece of red grass and a piece of green grass with a baseball field in it and a baseball field next to it
- **LoRA A+B+C+D** (CIDEr 1.45): a playground is surrounded by many buildings and a road
- **full FT** (CIDEr 0.84): a playground with a basketball field next to it is next to a road.

### Repetitive output: LoRA A+B — `rsicd_test_00464`

- **Ref 1:** this largeland is a vast area of pasture .
- **Ref 2:** beside the pasture is a bare land .
- **zero-shot** (CIDEr 0.50): a field of green grass
- **linear** (CIDEr 0.00): many green trees are in two sides of a piece of green meadow with a piece of bareland in two sides of a piece of green meadow
- **LoRA A+B** (CIDEr 0.00): many green trees are in a piece of green meadow with a piece of green meadow with a piece of green meadow with a piece of green and a piece
- **LoRA A+B+C+D** (CIDEr 0.43): it is a piece of green meadow
- **full FT** (CIDEr 0.46): the meadow is green, smooth and endless.

### Lowest full-FT score — `rsicd_test_00363`

- **Ref 1:** narrow roads were built around the farm .
- **Ref 2:** some land is a bare large surface .
- **zero-shot** (CIDEr 0.34): a satellite image of a farm in the middle of a field
- **linear** (CIDEr 0.00): many pieces of farmlands and farmlands are in two sides of a piece of farmlands and several pieces of farmlands are in two sides
- **LoRA A+B** (CIDEr 0.00): many pieces of farmlands and some green trees are together in two sides of a rectangular green pond with two parallel lines of small ponds in two sides of
- **LoRA A+B+C+D** (CIDEr 0.00): many pieces of green farmlands are together
- **full FT** (CIDEr 0.00): many pieces of farmlands are together.
