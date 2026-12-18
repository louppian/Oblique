"""Run sections together, reading each corruption sweep only once."""
from dataset import CLASSES
import section51_references as references
import section52_trajectories as trajectories
import section53_planes as planes
import section54_rankings as rankings
import section55_generalization as generalization
import section57_classification as classification

def main():
    references.run()
    trajectories.run(planes.run())
    for dataset in CLASSES:
        observed=classification.run(dataset)
        rankings.run(dataset,observed)
        generalization.run(dataset)
    # Section 5.6 retains its separate, longer stability.py run.

if __name__=='__main__':main()
