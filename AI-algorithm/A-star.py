def h(state, goal):
    return sum(state[i] != goal[i] and state[i] != 0
               for i in range(9))

def astar(start, goal):
    open_list = [(start, 0)]
    visited = set()

    while open_list:
        state, g = min(open_list,
                       key=lambda x: x[1] + h(x[0], goal))
        open_list.remove((state, g))

        if state == goal:
            return g

        if state in visited:
            continue
        visited.add(state)

        zero = state.index(0)

        for move in [-3, 3, -1, 1]:
            new = zero + move

            if 0 <= new < 9 and not (
                move == -1 and zero % 3 == 0 or
                move == 1 and zero % 3 == 2
            ):
                s = list(state)
                s[zero], s[new] = s[new], s[zero]
                open_list.append((tuple(s), g + 1))

    return -1
  


start = (1, 2, 3, 4, 0, 6, 7, 5, 8)
goal  = (1, 2, 3, 4, 5, 6, 7, 8, 0)

print("Moves =", astar(start, goal))
