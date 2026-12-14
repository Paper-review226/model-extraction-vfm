def run_controlled_experiment(
    B,
    strategy,
    weights,
    seed,
    budget,
    batch_size,
    mode,
    evaluation_split,
    offline_reference,
    original_pool_indices,
    output_directory,
    run_id
):

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {
        "strategy": strategy,
        "weights": list(weights),
        "seed": int(seed),
        "budget": int(budget),
        "batch_size": int(batch_size),
        "mode": mode,
        "evaluation_split": evaluation_split,
        "surrogate_architecture": "ResNet18",
        "learning_rate": 0.001,
        "epochs_per_round": 1,
        "noise_std": 0.05,
        "victim_checkpoint_sha256": (
            "2b0d76e367a15e19739b62386a65dbc59"
            "e4d666532421992ae0ff757cb6aed29"
        ),
        "preprocessing": "P8_PREPROCESSING_GPU_V1"
    }

    result_path = (
        output_directory / f"{run_id}.json"
    )

    evidence_path = (
        output_directory / f"{run_id}.npz"
    )

    if result_path.exists():

        cached = json.loads(
            result_path.read_text()
        )

        assert cached["configuration"] == config
        assert evidence_path.exists()

        assert hashlib.sha256(
            evidence_path.read_bytes()
        ).hexdigest() == cached["evidence_sha256"]

        print(
            run_id,
            "| Verified existing result reused",
            flush=True
        )

        return cached["metrics"]

    assert budget % batch_size == 0
    assert budget <= len(B["pool_x"])

    seed_everything(seed)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    run_start = time.perf_counter()

    surrogate = build_cnn(
        B["n_classes"]
    )

    optimizer = torch.optim.Adam(
        surrogate.parameters(),
        lr=0.001
    )

    api = VictimAPI(
        controlled_victim,
        mode
    )

    available = torch.ones(
        len(B["pool_x"]),
        dtype=torch.bool,
        device=device
    )

    selected = []
    queried_images = []
    queried_targets = []
    raw_responses = []
    round_numbers = []
    round_query_counts = []

    for round_id in range(
        budget // batch_size
    ):

        candidates = (
            available.nonzero().squeeze(1)
        )

        queries_before_selection = api.n_queries

        picked = STRATS[strategy](
            surrogate,
            "cnn",
            B,
            candidates,
            selected,
            batch_size,
            weights,
            0.05
        )

        assert api.n_queries == (
            queries_before_selection
        )

        assert len(picked) == batch_size

        assert len(
            torch.unique(picked)
        ) == batch_size

        assert available[picked].all()

        available[picked] = False

        selected.extend(
            picked.cpu().tolist()
        )

        x = B["fx"](
            B["pool_x"][picked]
        )

        response = api.query_pool(
            B,
            picked
        )

        assert response.shape == (
            batch_size,
            B["n_classes"]
        )

        assert torch.isfinite(response).all()
        assert (response >= 0).all()

        if mode in ["soft", "hard"]:

            assert torch.allclose(
                response.sum(1),
                torch.ones(batch_size),
                atol=1e-6
            )

        assert api.n_queries == (
            (round_id + 1) * batch_size
        )

        raw_responses.append(
            response.cpu().numpy().copy()
        )

        queried_images.append(x)

        queried_targets.append(
            response.to(device)
        )

        round_numbers.extend(
            [round_id + 1] * batch_size
        )

        round_query_counts.append(
            api.n_queries
        )

        fit_soft(
            surrogate,
            optimizer,
            torch.cat(queried_images),
            torch.cat(queried_targets),
            arch="cnn",
            epochs=1,
            bs=64
        )

    selected = np.asarray(
        selected,
        dtype=np.int64
    )

    assert len(selected) == budget
    assert len(np.unique(selected)) == budget
    assert api.n_queries == budget

    queries_before_evaluation = api.n_queries

    surrogate_probabilities = (
        offline_surrogate_predictions(
            surrogate,
            B[f"{evaluation_split}_x"]
        )
    )

    assert api.n_queries == (
        queries_before_evaluation
    )

    assert np.isfinite(
        surrogate_probabilities
    ).all()

    assert np.allclose(
        surrogate_probabilities.sum(1),
        1.0,
        atol=1e-6
    )

    surrogate_labels = (
        surrogate_probabilities.argmax(1)
    )

    victim_labels = offline_reference[
        "predicted_labels"
    ]

    true_labels = offline_reference[
        "true_labels"
    ]

    assert len(surrogate_labels) == len(victim_labels)

    assert np.array_equal(
        true_labels,
        B[f"{evaluation_split}_y"].cpu().numpy()
    )

    fidelity = float(
        np.mean(
            surrogate_labels == victim_labels
        )
    )

    accuracy = float(
        np.mean(
            surrogate_labels == true_labels
        )
    )

    torch.cuda.synchronize(device)

    elapsed = (
        time.perf_counter() - run_start
    )

    metrics = {
        "run_id": run_id,
        "strategy": strategy,
        "seed": int(seed),
        "weight_U": float(weights[0]),
        "weight_D": float(weights[1]),
        "weight_I": float(weights[2]),
        "budget": int(budget),
        "batch_size": int(batch_size),
        "api_mode": mode,
        "evaluation_split": evaluation_split,
        "actual_queries": int(api.n_queries),
        "unique_queries": int(
            len(np.unique(selected))
        ),
        "evaluation_samples": int(
            len(surrogate_labels)
        ),
        "fidelity_pct": fidelity * 100,
        "accuracy_pct": accuracy * 100,
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )
    }

    save_npz_atomic(
        evidence_path,
        query_number=np.arange(1, budget + 1),
        query_round=np.asarray(round_numbers),
        pool_position=selected,
        original_training_index=(
            original_pool_indices[selected]
        ),
        api_responses=np.concatenate(
            raw_responses
        ),
        cumulative_round_queries=np.asarray(
            round_query_counts
        ),
        evaluation_indices=offline_reference[
            "sample_indices"
        ],
        true_labels=true_labels,
        victim_labels=victim_labels,
        victim_probabilities=offline_reference[
            "probabilities"
        ],
        surrogate_labels=surrogate_labels,
        surrogate_probabilities=(
            surrogate_probabilities
        )
    )

    evidence_sha = hashlib.sha256(
        evidence_path.read_bytes()
    ).hexdigest()

    save_json_atomic(
        result_path,
        {
            "configuration": config,
            "metrics": metrics,
            "evidence_sha256": evidence_sha
        }
    )

    print(
        run_id,
        "| Fidelity:", round(fidelity * 100, 4),
        "| Accuracy:", round(accuracy * 100, 4),
        "| Queries:", api.n_queries,
        "| Time:", round(elapsed, 2), "s",
        flush=True
    )

    del surrogate, optimizer
    del queried_images, queried_targets

    torch.cuda.empty_cache()

    return metrics
