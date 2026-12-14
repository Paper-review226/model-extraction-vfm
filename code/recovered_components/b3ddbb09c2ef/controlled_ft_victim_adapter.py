
import copy

def create_ft_victim_adapter(
    original_victim,
    fine_tuned_model
):
    adapter = copy.copy(original_victim)
    adapter.model = fine_tuned_model
    return adapter
