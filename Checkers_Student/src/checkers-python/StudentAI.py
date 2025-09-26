
from copy import deepcopy
import math
import time
import random
from BoardClasses import Board


class StudentAI():
    def __init__(self, col, row, p):
        """
        Initializes StudentAI.
        @param col: Number of columns on the board
        @param row: Number of rows on the board
        @param p: Number of rows occupied by checkers at the start
        """
        self.col = col
        self.row = row
        self.p = p
        self.q = row - (2 * p)
        if self.q <= 0 or self.row != 2 * self.p + self.q or (self.col * self.p % 2 != 0):
            raise ValueError("Invalid board configuration!")

        self.board = Board(col, row, p)
        self.board.initialize_game()
        self.color = 2  
        self.opponent = {1: 2, 2: 1}
        self.move_count = 2   
        self.total_time = 480
        self.time_used = 0 
        self.max_move_time = 10 
        self.buffer_time = 1.0  
        self.minmax = False
        self.minmax_threshold = 180
        self.selection_iteration = 200 
        self.max_playout_depth = 300  
        self.iterations_per_step = 20    
        self.initialize_mcts()

    def get_move(self, move):
        """
        Determines the best move using Minimax with Alpha-Beta Pruning or MCTS.
        @param move: Move object describing the opponent's last move
        @return: Move object for the AI's chosen move
        """
        start_time = time.time()
        remaining_time = self.total_time - self.time_used
        
        if remaining_time < self.total_time * 0.3:
            self.max_move_time = min(self.max_move_time, 5) 
            self.selection_iteration = max(50, int(self.selection_iteration * 0.5))  
            self.max_playout_depth = max(100, int(self.max_playout_depth * 0.5))   
            
        if remaining_time < self.minmax_threshold:
            self.minmax = True
        expected_remaining_moves = max(5, int((self.col * self.row) / 4 - self.move_count))
        safe_move_time = min(
            self.max_move_time,
            (remaining_time - 20) / expected_remaining_moves 
        )
        
        safe_move_time = max(0.5, safe_move_time)
        if move:
            self.board.make_move(move, self.opponent[self.color])
            self.root = self.create_node(self.board, self.color)
        else:
            self.color = 1
            moves = self.board.get_all_possible_moves(self.color)
            index = random.randint(0, len(moves) - 1)
            inner_index = random.randint(0, len(moves[index]) - 1)

            move = moves[index][inner_index]
            self.board.make_move(move, self.color) 
            self.root = self.create_node(self.board, self.color)
            elapsed = time.time() - start_time
            self.time_used += elapsed
            return move
        moves = self.board.get_all_possible_moves(self.color)

        if len(moves) == 1 and len(moves[0]) == 1:
            move = moves[0][0]
            self.board.make_move(move, self.color) 
            self.root = self.create_node(self.board, self.color)
            elapsed = time.time() - start_time
            self.time_used += elapsed
            return move

        if self.minmax:
            deadline = start_time + safe_move_time - self.buffer_time
            move = self.minMax(self.color, 3, -float('inf'), float('inf'), deadline)[1]
            self.board.make_move(move, self.color)
            self.root = self.create_node(self.board, self.color)
            elapsed = time.time() - start_time
            self.time_used += elapsed
            return move

        deadline = start_time + safe_move_time - self.buffer_time
        best_move = self.find_best_move(deadline)
        self.board.make_move(best_move, self.color) 
        self.root = self.create_node(self.board, self.color)
        elapsed = time.time() - start_time
        self.time_used += elapsed
        self.move_count += 1

        return best_move

    def create_node(self, game_state, active_player, previous_action=None, parent_node=None):
        """Creates a node for the MCTS tree with a unique ID to make it hashable."""
        return {
            'id': id({}),
            'game_state': game_state,
            'active_player': active_player,
            'previous_action': previous_action,
            'parent_node': parent_node,
            'child_nodes': [],
            'visit_count': 0,
            'success_score': 0,
            'available_actions': self.generate_available_actions(game_state, active_player),
            'player_mapping': {1: 2, 2: 1}
        }

    def generate_available_actions(self, game_state, active_player):
        """Generates available moves for the active player."""
        return game_state.get_all_possible_moves(active_player)

    def create_mcts(self, initial_state, starting_player, iterations_per_step=50, max_playout_depth=200):
        """
        Initializes the Monte Carlo Tree Search (MCTS) parameters and root node.
        """
        return {
            'root': self.create_node(initial_state, starting_player),
            'iterations_per_step': iterations_per_step,
            'max_playout_depth': max_playout_depth,
            'player_mapping': {1: 2, 2: 1}
        }

    def initialize_mcts(self):
        """Initializes Monte Carlo Tree Search (MCTS) settings based on board size."""
        if hasattr(self, 'mct'):
            return

        if self.col >= 8 and self.row >= 8:
            if self.p == 2:
                self.selection_iteration, self.max_playout_depth = 200, 300
            elif self.p == 3:
                self.selection_iteration, self.max_playout_depth = 250, 350
            else:
                self.selection_iteration, self.max_playout_depth = 200, 300
        elif self.col >= 10:
            self.selection_iteration, self.max_playout_depth = 200, 300
        else:
            self.selection_iteration, self.max_playout_depth = 150, 250

        self.root = self.create_node(self.board, self.color)
        self.mct = self.create_mcts(self.board, self.color, self.selection_iteration, self.max_playout_depth)

    def get_next_unexplored_action(self, node):
        """Get an unexplored action and remove it from available actions"""
        if not node['available_actions']:
            return None
            
        current_move_group = node['available_actions'][-1]
        action = current_move_group.pop()
        
        if not current_move_group:
            node['available_actions'].pop()
            
        return action
    
    def has_unexplored_actions(self, node):
        """Check if there are any unexplored actions from this state"""
        return bool(node['available_actions'])
    
    def update_statistics(self, node, outcome):
        """Update node statistics based on simulation outcome"""
        node['visit_count'] += 1
        node['success_score'] += (outcome - node['success_score']) / node['visit_count']
    
    def select_best_child(self, node, exploration_weight=1.5):
        """Select child with highest UCB score"""
        if not node['child_nodes']:
            return None         
        best_child = None
        best_score = float('-inf')
        log_parent_visits = math.log(node['visit_count']) if node['visit_count'] > 0 else 0      
        for child in node['child_nodes']:
            if child['visit_count'] == 0:
                return child         
            exploitation = child['success_score']
            exploration = exploration_weight * math.sqrt(log_parent_visits / child['visit_count'])
            score = exploitation + exploration
            
            if score > best_score:
                best_score = score
                best_child = child   
        return best_child
    
    def get_most_visited_child(self, node):
        """Return the child with the most visits (for final move selection)."""
        if not node['child_nodes']:
            return None    
        return max(node['child_nodes'], key=lambda child: child['visit_count'], default=None)

    def tree_policy(self):
        """Navigate through the tree to find a node for expansion or simulation"""
        current = self.root
        while not self.is_terminal_state(current) and not self.has_unexplored_actions(current):
            if current['child_nodes']:
                child = self.select_best_child(current)
                if child is None:
                    break
                current = child
            else:
                break
                
        if self.has_unexplored_actions(current):
            return self.expand_node(current)         
        return current
    
    def expand_node(self, node):
        """Create a new child node by taking an unexplored action"""
        action = self.get_next_unexplored_action(node)
        if not action:
            return node  
        new_state = deepcopy(node['game_state'])
        new_state.make_move(action, node['active_player'])
        
        child = self.create_node(
            new_state, 
            self.opponent[node['active_player']],
            action,
            node
        )
        node['child_nodes'].append(child)
        return child
    
    def default_policy(self, state, player):
        """Select a random action from available moves (for simulation)"""
        all_moves = state.get_all_possible_moves(player)
        if not all_moves:
            return None          
        group_idx = random.randint(0, len(all_moves) - 1)
        if not all_moves[group_idx]:
            for i in range(len(all_moves)):
                if all_moves[(group_idx + i) % len(all_moves)]:
                    group_idx = (group_idx + i) % len(all_moves)
                    break
            else:
                return None 
                
        move_idx = random.randint(0, len(all_moves[group_idx]) - 1)
        return all_moves[group_idx][move_idx]
    
    def simulate(self, start_node):
        """Run a random playout from the given node"""
        current_state = deepcopy(start_node['game_state'])
        current_player = start_node['active_player']
        max_depth = min(100, self.max_playout_depth)
        for _ in range(max_depth):
            result = current_state.is_win(self.opponent[current_player])
            if result != 0:
                break
                
            move = self.default_policy(current_state, current_player)
            if not move:
                break
                
            current_state.make_move(move, current_player)
            current_player = self.opponent[current_player]
        
        if result == 0:
            return 0  
        elif result == self.opponent[start_node['active_player']]:
            return 1 
        else:
            return -1  
    
    def backpropagate(self, node, result):
        """Update statistics in all nodes along the path to root"""
        current = node
        while current:
            self.update_statistics(current, result)
            result = -result 
            current = current['parent_node']
    
    def is_terminal_state(self, node):
        """Check if node represents a terminal game state"""
        return bool(node['game_state'].is_win(self.opponent[node['active_player']]))
    
    def find_best_move(self, deadline):
        """
        Run MCTS until deadline or max iterations and return the best move.
        """
        max_iterations = 400 
        search_iterations = 0
        iteration_batch = 5  

        while search_iterations < max_iterations and time.time() < deadline:
            search_iterations += 1
            for _ in range(iteration_batch):
                if time.time() >= deadline - 0.05: 
                    break
                leaf = self.tree_policy()
                result = self.simulate(leaf)
                self.backpropagate(leaf, result)
        best_child = self.get_most_visited_child(self.root)
        return best_child['previous_action'] if best_child else self.quick_fallback_move()


    def minMax(self, player, depth, alpha, beta, deadline):
        """
        Minimax with Alpha-Beta Pruning and time checks.
        @param deadline: Time at which to stop the search
        """
        if time.time() > deadline:
            return self.quick_heuristic(player), None         
        if depth == 0:
            return self.quick_heuristic(player), None  
        best_move = None
        moves = self.board.get_all_possible_moves(player)
        if player == self.color:
            max_score = -float('inf')
            for move_group in moves:
                for move in move_group:
                    self.board.make_move(move, player)
                    if time.time() > deadline:
                        score = self.quick_heuristic(player)
                    else:
                        score, _ = self.minMax(self.opponent[self.color], depth - 1, alpha, beta, deadline)
                        
                    self.board.undo()

                    if score > max_score:
                        max_score = score
                        best_move = move

                    alpha = max(alpha, max_score)
                    if beta <= alpha or time.time() > deadline: 
                        break
                        
                if time.time() > deadline:
                    break
                    
            return max_score, best_move

        else:
            min_score = float('inf')
            for move_group in moves:
                for move in move_group:
                    self.board.make_move(move, player)             
                    if time.time() > deadline:
                        score = self.quick_heuristic(player)
                    else:
                        score, _ = self.minMax(self.color, depth - 1, alpha, beta, deadline)
                        
                    self.board.undo()

                    if score < min_score:
                        min_score = score
                        best_move = move

                    beta = min(beta, min_score)
                    if beta <= alpha or time.time() > deadline:  
                        break
                        
                if time.time() > deadline:
                    break
                    
            return min_score, best_move

    def quick_heuristic(self, color):
        """
        A faster version of heuristic evaluation focused only on piece count and kings.
        """
        ai_pawns = 0
        ai_kings = 0
        opp_pawns = 0
        opp_kings = 0
        
        transfer_color = {'B': 1, 'W': 2}
        for row in range(self.board.row):
            for col in range(self.board.col):
                checker = self.board.board[row][col]
                if checker.color == '.':
                    continue
                    
                player_side = transfer_color[checker.color]
                
                if player_side == color:
                    if checker.is_king:
                        ai_kings += 1
                    else:
                        ai_pawns += 1
                else:
                    if checker.is_king:
                        opp_kings += 1
                    else:
                        opp_pawns += 1
        
        return (ai_pawns + 2 * ai_kings) - (opp_pawns + 2 * opp_kings)

    def heuristic_value(self, color):
        """
        Evaluates the heuristic value of the current board state for the given player.
        Only used when there's sufficient time.
        """
        self_heu_value = [0] * 3 
        op_heu_value = [0] * 3
        weights = [5, 10, 2]
        transfer_color = {'B': 1, 'W': 2}
        bottom_line = {1: 0, 2: self.board.col - 1}
        for row in range(self.board.row):
            for col in range(self.board.col):
                checker = self.board.board[row][col]
                if checker.color == '.':
                    continue 
                player_side = transfer_color[checker.color]
                is_king = checker.is_king
                if player_side == color:
                    heu_value = self_heu_value
                else:
                    heu_value = op_heu_value
                heu_value[0] += 1 if not is_king else 0  
                heu_value[1] += 1 if is_king else 0  
                if row == bottom_line[player_side]:
                    heu_value[2] += 1
        final_score = sum(weights[i] * (self_heu_value[i] - op_heu_value[i]) for i in range(3))
        
        return final_score