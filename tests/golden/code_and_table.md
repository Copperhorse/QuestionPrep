# Data structures

## Stack

A stack is a last-in first-out collection. Pushing adds an element to the top and popping removes the most recently added element, so both operations run in constant time.

```python
class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)
```

## Complexity

| Operation | Stack | Queue |
|-----------|-------|-------|
| push      | O(1)  | O(1)  |
| pop       | O(1)  | O(1)  |
| peek      | O(1)  | O(1)  |
