from src.analysis.bucket_transition_learner import BucketTransitionLearner
L = BucketTransitionLearner(K=18, enumeration_mode="A3")
x = [1, 7, 9, 5, 2]
print(L._stratified_k(x))    # [1, 5, 7, 4, 1], sum 18, no zeros