# EventNet V0.1

Next research iteration of the event-recurrent prototype.

## What changed from V0

- Learned neural scheduler for top-k event routing.
- Straight-through differentiable routing during training.
- Separate learned completion/halting head; answer confidence is never used for stopping.
- Halting supervision uses actual reachable graph work (`completion_steps`).
- Randomized long-horizon training (8–32 recurrent steps) while task depth remains 1–8.
- Adaptive dense recurrent baseline with the same learned halting mechanism.
- Positive/negative accuracy reported separately.
- Optional directionality and top-k/halting ablations.

## Colab workflow

The tested V0.1 project is stored in `eventnet_v01.zip`.

In Colab:

```python
!git clone https://github.com/faid0/eventnet-research.git
%cd eventnet-research
!unzip -o eventnet_v01.zip
%cd eventnet_v01
!pip install -r requirements.txt
```

Then run the experiment:

```python
!python run_v01.py --quick
```

For the full run:

```python
!python run_v01.py
```

Future updates only require:

```python
!git pull
```

## Local smoke test

```bash
unzip -o eventnet_v01.zip
cd eventnet_v01
python tests_v01.py
```

## Important implementation detail

During training, EventNet computes candidate updates densely and applies a straight-through hard top-k gate. This is intentional: it lets task gradients train the scheduler. During evaluation, only selected node states use the expensive recurrent update. Dense message construction and scheduler scoring are still present in V0.1, so logical update savings should not yet be interpreted as equivalent wall-clock savings.

## Next research gate

Do not add online plastic weights until V0.1 establishes that routing + halting generalize across at least two variable-depth synthetic tasks. If they do, V0.2 should add low-rank fast weights and a one-shot associative-memory benchmark.
