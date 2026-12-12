# General information (Rule set)
- Cells can have different traits (specializations)
- the more they specialize, the better they are in this specific area, but lose in other areas
- the following list gives a list of traits that the cells can evolve
- the list of expressions gives the consequences of the traits in the simulation

- cells die at 0 ATP



# List of Traits
- "Trait values" between 0 and 1
- Initial conditions are 0.5 for all "Trait values"
- CellEnergy = Sum(over traits)(consumption/production * "Trait value")
    - production values are positive, consumption values are negative
- Lookup table:
    - "++":  2
    - "+":   1
    - "0":   0
    - "-":  -1
    - "--": -2
- Every trait costs ATP per tick


## Energy production
+ produces 71 ATP
+ converts "background" energy into usable energy (ATP)             (energy production ++)
- slower movement (except in confined space)                        (movement speed -)
- less resilience to being killed by predators                      (resilience -)

## Reproduction
- consumes 20 ATP
+ higher rate of reproduction                                       (reproduction rate ++)
- slower movement (except in confined space)                        (movement -)
- less resilience to being killed by predators                      (resilience -)

## Structural
+ consumes 10 ATP
+ can bind to other cells or create confined spaces                 (connecting ++)
+ more resilience to being killed by predators                      (resilience +)
- slower                                                            (movement --)
- worse at overtaking                                               (overtaking -)

## Movement efficiency
+ consumes 10 ATP
+ faster movement                                                   (movement speed +)
- less resilience to being killed by predators                      (resilience -)

## Overtaking
+ consumes 30 ATP
+ can kill other cells more easily                                  (overtaking ++)
- cannot bind well to other cells                                   (connecting -)
- slower reproduction rate                                          (reproduction -)


# List of Expressions
- energy production
- reproduction rate
- movement speed
- connecting to other cells
- resilience
- overtaking


# Confined spaces
- created when a cell connects to itself through other cells (closed loop)
    - use fastest detection algorithm of closed loops available
- all cells that are connected form a "wall"
- the movement of the confined space is defined by all cells in the "wall"
- all cells inside the "wall" can still move but not break out of the wall (except if they kill a "wall"-cell)
- movement of the cells is now relative to the "wall" final_cell_movement = "wall"_movement + cell_movement


# Killing other cells
- the cell can decide to kill if its ATP value is more than 100
- killing takes 20 ticks and costs 100 ATP
    - higher "overtaking" expression reduces ATP amount
- comparison of overtaking to resilience, higher stat wins
- killing a cell releases its ATP
- killing a cell removes its bound to other cells
- the ATP from the dead cell can be grabbed by surrounding cells
    - "spills" its contents in an area twice as the cell itself
    - all cells in the area get some ATP defined by the distance to the center of the now dead cell (share = ATP × (1 − d / radius_max))
    - purely proximity based

# Energy
- background energy already in the simulation
- background energy needs to be converted to ATP to be usable for a cell

# Reproduction
- the cell can decide to reproduce if the Cell Energy is 400 (lower if reproduction trait is higher)
- each "Trait value" can change randomly by as much as 0.04
- reproduction creates a new cell with 20 ATP
- the old cell looses 350 ATP
