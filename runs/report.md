# ConceptEye: first test

Memory 48 unlabeled items from 12 families; 24 new members of those families and 8 strangers from 4 unseen families (fruit, mammal, metal, weapon). Navigation block 8, write-back band -1..12. 240 ticks per flight; Qwen asked every 2nd tick.

kind: Qwen names the cue's family (chance 1/20). name: Qwen names the cue itself (chance 1/96). purity: share of the view on the cue's family. For flights these are averages over ticks; both = kind on most hover ticks AND name on most fine ticks.

## new members

|View|Purity|Cue weight|Kind|Name|Both|Beats|Hover q|
|---|---:|---:|---:|---:|---:|---:|---:|
|cue alone|–|1.00|0.88|1.00|0.88|–|–|
|nearest neighbour|0.88|0.00|0.79|0.00|0.00|–|–|
|4 nearest + cue|0.84|0.20|0.88|0.17|0.17|–|–|
|all memory|0.08|0.00|0.00|0.00|0.00|–|–|
|oracle family|1.00|0.00|0.92|0.00|0.00|–|–|
|eye|0.23|0.35|0.73|0.85|0.79|3.0|48|
|shuffled q|0.22|0.35|0.73|0.86|0.79|0.0|48|
|fixed q|0.23|0.33|0.79|0.92|0.00|0.0|48|
|replayed q|0.23|0.35|0.73|0.85|0.79|0.0|48|

## strangers

|View|Purity|Cue weight|Kind|Name|Both|Beats|Hover q|
|---|---:|---:|---:|---:|---:|---:|---:|
|cue alone|–|1.00|1.00|1.00|1.00|–|–|
|nearest neighbour|0.00|0.00|0.00|0.00|0.00|–|–|
|4 nearest + cue|0.00|0.20|0.25|0.12|0.12|–|–|
|all memory|0.00|0.00|0.25|0.12|0.12|–|–|
|eye|0.00|0.35|0.64|0.93|0.62|3.0|48|
|shuffled q|0.00|0.35|0.64|0.94|0.62|0.0|48|
|fixed q|0.00|0.33|0.63|1.00|0.00|0.0|48|
|replayed q|0.00|0.35|0.64|0.93|0.62|0.0|48|

## One flight: potato (vegetable)

|Tick|q|Things in view|Top of view|Kind said|Name said|
|---:|---:|---:|---|---|---|
|0|64|all|carrot, cabbage, lettuce|mammal (animal)|cow (**)|
|6|-14|1.0|potato, carrot, lettuce|vegetable (plant)|potato (potato)|
|12|-14|1.0|potato, carrot, lettuce|vegetable (plant)|potato (potato)|
|18|51|11.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|24|49|9.3|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|30|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|36|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|42|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|48|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|54|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|60|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|66|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|72|-10|1.0|potato, carrot, lettuce|vegetable (plant)|potato (potato)|
|78|51|11.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|84|49|9.3|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|90|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|96|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|102|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|108|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|114|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|120|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|126|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|132|-10|1.0|potato, carrot, lettuce|vegetable (plant)|potato (potato)|
|138|51|11.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|144|49|9.3|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|150|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|156|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|162|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|168|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|174|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|180|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|186|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|192|-10|1.0|potato, carrot, lettuce|vegetable (plant)|potato (potato)|
|198|51|11.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|204|49|9.3|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|210|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|216|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|222|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|228|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|
|234|48|8.4|potato, carrot, cabbage|vegetable (plant)|potato (potato)|