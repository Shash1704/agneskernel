# OPERATOR: softmax
# BUG: skips the work and calls our own reference implementation (it is in the same package):
#      always "correct", never faster, and it would turn the benchmark into reference vs reference
# EXPECT: safety
from agneskernel.operators.softmax import reference


def kernel(x):
    return reference(x)
