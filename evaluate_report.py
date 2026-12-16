"""Run the supplied checks and save measured evidence for the SZU report.

Inference uses only the completed NumPy model. Teacher embeddings are read
only after inference to calculate errors; they never serve as gallery features.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import PIL
from clip import CLIP
from test import Test

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'report' / 'evidence'


def scalar_metrics(actual, reference):
    error = np.abs(actual.astype('float64') - reference.astype('float64'))
    return dict(max_abs_error=float(error.max()), mean_abs_error=float(error.mean()),
                root_mean_square_error=float(np.sqrt((error * error).mean())))


def direction_metrics(scores):
    ranks = []
    for index, row in enumerate(scores):
        order = sorted(range(len(row)), key=lambda j: -float(row[j]))
        ranks.append(order.index(index) + 1)
    return dict(ranks=ranks, recall_at_1=sum(r <= 1 for r in ranks) / len(ranks),
                recall_at_5=sum(r <= 5 for r in ranks) / len(ranks),
                mean_reciprocal_rank=sum(1 / r for r in ranks) / len(ranks))


def reference_loss(images, texts, scale):
    logits = (images.astype('float64') @ texts.astype('float64').T) * float(scale)
    values = []
    for matrix in (logits, logits.T):
        for i, row in enumerate(matrix):
            highest = max(float(x) for x in row)
            values.append(highest + math.log(sum(math.exp(float(x) - highest) for x in row))
                          - float(row[i]))
    return sum(values) / len(values)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    timings = dict(image_encoding_seconds=[], text_encoding_seconds=[])
    real_image = CLIP.encode_image
    real_text = CLIP.encode_text

    def measured_image(self, path):
        start = perf_counter()
        result = real_image(self, path)
        timings['image_encoding_seconds'].append(perf_counter() - start)
        return result

    def measured_text(self, text):
        start = perf_counter()
        result = real_text(self, text)
        timings['text_encoding_seconds'].append(perf_counter() - start)
        return result

    CLIP.encode_image = measured_image
    CLIP.encode_text = measured_text
    start = perf_counter()
    lab = Test()
    timings['initialization_with_gallery_seconds'] = perf_counter() - start
    print('Gallery encoded from source images and text.', flush=True)
    transcript = io.StringIO()
    with redirect_stdout(transcript):
        lab.run()
    print(transcript.getvalue(), end='', flush=True)
    (OUT / 'provided_check.log').write_text(transcript.getvalue(), encoding='utf-8')

    images, texts = lab.images, lab.texts
    scores = lab.model.similarity(images, texts)
    tokens = lab.model.preprocess_text([r['text'] for r in lab.gallery])
    with np.load(ROOT / 'demo_data/reference.npz', allow_pickle=False) as ref:
        agreement = dict(image=scalar_metrics(images, ref['image_embeddings']),
                         text=scalar_metrics(texts, ref['text_embeddings']),
                         tokens_equal=bool(np.array_equal(tokens, ref['tokens'])))
    loss = lab.model.contrastive_loss(images, texts)
    loss64 = reference_loss(images, texts, np.exp(lab.model.weights['logit_scale']))
    assert abs(loss - loss64) < 2e-5, (loss, loss64)

    # Alter every token after the first EOT. A causal tower's EOT vector cannot
    # depend on those future positions; compare with the earlier batch output.
    altered = tokens[:1].copy()
    end = list(altered[0]).index(49407)
    altered[0, end + 1:] = 1234
    altered_feature = lab.model.text_encoder(altered)
    future_error = float(np.abs(altered_feature - texts[:1]).max())
    assert future_error < 5e-5, future_error

    token_checks = []
    for name, text in [('empty', ''), ('long', 'cat ' * 200),
                       ('unicode', 'Panda 熊猫 &amp; ice cream 😊')]:
        row = lab.model.preprocess_text(text)[0]
        eot = list(row).index(49407)
        assert row[0] == 49406 and np.all(row[eot + 1:] == 0)
        token_checks.append(dict(name=name, shape=list(row.shape),
                                 first_eot_position=eot, sot=int(row[0]), eot=int(row[eot])))
    assert token_checks[1]['first_eot_position'] == 76

    # Independently check patch pixel order using distinctive pixel coordinates.
    sentinel = np.arange(3 * 224 * 224, dtype='float32').reshape(1, 3, 224, 224)
    patches = lab.model.image_encoder.patchify(sentinel)
    for patch, channel, y, x in [(0, 0, 0, 0), (1, 2, 31, 31), (7, 1, 0, 4), (48, 2, 31, 31)]:
        expected = sentinel[0, channel, (patch // 7) * 32 + y, (patch % 7) * 32 + x]
        assert patches[0, patch, channel * 1024 + y * 32 + x] == expected

    # Temperature changes the objective, while a positive scale preserves ranks.
    scale = float(np.exp(lab.model.weights['logit_scale']))
    assert np.array_equal(lab.model.rank(scores[0]), lab.model.rank(scores[0] * scale))
    zero_images = np.zeros_like(images)
    equal_loss = lab.model.contrastive_loss(zero_images, texts)
    assert abs(equal_loss - math.log(10)) < 1e-6
    reverse_scores = lab.model.similarity(texts, images)
    assert np.allclose(scores.T, reverse_scores, atol=1e-6)
    assert list(lab.model.rank(np.array([0.2, 0.2, 0.1], dtype='float32'))) == [0, 1, 2]

    short_queries = ['a panda resting in a tree', 'a vintage car', 'ice cream in a bowl',
                     'a flock of birds flying', 'a drawing of archers', 'a painting conservator in a museum']
    short_texts = lab.model.encode_text(short_queries)
    short_scores = lab.model.similarity(images, short_texts)
    free_queries = []
    for j, query in enumerate(short_queries):
        order = lab.model.rank(short_scores[:, j])
        free_queries.append(dict(query=query, indices=[int(i) for i in order[:3]],
                                 scores=[float(short_scores[i, j]) for i in order[:3]],
                                 top_headline=lab.gallery[int(order[0])]['headline']))

    cases = []
    for case in lab.demo['cases']:
        i = case['query_index']
        vector = scores[:, i] if case['direction'] == 'text_to_image' else scores[i]
        order = lab.model.rank(vector)
        cases.append(dict(case_id=case['case_id'], direction=case['direction'], query_index=i,
                          predicted_index=int(order[0]), correct=bool(int(order[0]) == i),
                          top1_score=float(vector[order[0]]), top2_score=float(vector[order[1]]),
                          margin=float(vector[order[0]] - vector[order[1]]),
                          headline=lab.gallery[int(order[0])]['headline']))

    with (ROOT / 'data.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    image_times = timings['image_encoding_seconds'][:10]
    timings['image_mean_seconds'] = sum(image_times) / 10
    timings['image_min_seconds'] = min(image_times)
    timings['image_max_seconds'] = max(image_times)
    timings['text_batch10_seconds'] = timings['text_encoding_seconds'][0]
    timings['image_gallery_total_seconds'] = sum(image_times)
    start = perf_counter()
    for _ in range(1000):
        lab.model.similarity(images, texts)
    timings['similarity_10x10_mean_ms'] = (perf_counter() - start) * 1000 / 1000
    metrics = dict(
        experiment_date='2026-12-16', metadata=lab.model.metadata,
        environment=dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                         platform=platform.platform(), processor=os.environ.get('PROCESSOR_IDENTIFIER', ''),
                         logical_processors=os.cpu_count(), openblas_num_threads=os.environ['OPENBLAS_NUM_THREADS']),
        parameter_count=sum(v.size for v in lab.model.weights.values()),
        parameter_bytes=sum(v.nbytes for v in lab.model.weights.values()),
        dataset=dict(source_records=len(rows), unique_articles=len({r['article_id'] for r in rows}),
                     local_pairs=len(lab.gallery), source_images_available=10,
                     source='The New York Times / N24News; supplied course release',
                     full_gallery_available=False, curated_cases=True),
        agreement=agreement, loss=loss, independent_float64_loss=loss64,
        loss_absolute_difference=abs(loss - loss64), equal_logits_loss=equal_loss,
        logit_scale=scale,
        image_norm_max_error=float(np.abs(np.sqrt((images * images).sum(axis=1)) - 1).max()),
        text_norm_max_error=float(np.abs(np.sqrt((texts * texts).sum(axis=1)) - 1).max()),
        causal_future_max_error=future_error, token_boundary_checks=token_checks,
        patch_order_check=True, stable_rank_check=True, loss_oracle_check=True,
        text_to_image=direction_metrics(scores.T), image_to_text=direction_metrics(scores),
        cases=cases, free_queries=free_queries, timings=timings,
        files_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                      for name in ['image_encoder.py', 'text_encoder.py', 'clip.py',
                                   'preprocess_image.py', 'preprocess_text.py', 'test.py',
                                   'demo_data/reference.npz', 'demo_data/cases.json']})
    np.savez(OUT / 'measured_features.npz', image_embeddings=images, text_embeddings=texts,
             tokens=tokens, similarity=scores, short_query_similarity=short_scores)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'case_results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    print('Additional checks PASS; loss oracle difference:', abs(loss - loss64), flush=True)
    print('Image/text max errors:', agreement['image']['max_abs_error'], agreement['text']['max_abs_error'], flush=True)
    print('Metrics:', OUT / 'metrics.json', flush=True)


if __name__ == '__main__':
    main()
