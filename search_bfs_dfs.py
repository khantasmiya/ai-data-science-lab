"""BFS and DFS traversal of a small website graph."""
from collections import deque

website = {
    "Home": ["About", "Products"],
    "About": ["Team", "Contact"],
    "Products": ["Cart", "Login"],
    "Team": [], "Contact": [], "Cart": [], "Login": [],
}


def dfs(start):
    visited, stack = set(), [start]
    while stack:
        page = stack.pop()
        if page not in visited:
            print(" -", page)
            visited.add(page)
            stack.extend(p for p in reversed(website[page]) if p not in visited)


def bfs(start):
    visited, queue = set(), deque([start])
    while queue:
        page = queue.popleft()
        if page not in visited:
            print(" -", page)
            visited.add(page)
            queue.extend(p for p in website[page] if p not in visited)


print("DFS:")
dfs("Home")
print("BFS:")
bfs("Home")
