# k5 예측: 맞춘 / 틀린 에피소드

모델: LogReg(C=1, balanced) + 최종 5피처
- LOO Acc **0.896** (43/48)
- 5-fold OOF Acc **0.875** (42/48)
- In-sample Acc **0.917** (참고, 낙관적)

## LOO에서 틀린 에피소드

 episode label_name  loo_pred  loo_prob
       2    success         0  0.075228
      15       fail         1  0.775220
      24    success         0  0.123145
      34    success         0  0.249127
      44       fail         1  0.762417

## 5-fold OOF에서 틀린 에피소드

 episode label_name  cv5_pred  cv5_prob  cv5_fold
       2    success         0  0.086768         1
      13       fail         1  0.532137         3
      15       fail         1  0.621347         0
      24    success         0  0.196056         0
      34    success         0  0.257554         3
      44       fail         1  0.774863         3

## LOO·5-fold 둘 다 맞춘 에피소드

1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 48

(n=42)

## LOO 기준 맞춘 에피소드 (성공)
9, 14, 16, 17, 20, 22, 23, 26, 27, 29, 30, 31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 46, 47

## LOO 기준 맞춘 에피소드 (실패)
1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 18, 19, 21, 25, 28, 35, 45, 48

## LOO 오분류 유형
- success→fail: [2, 24, 34]
- fail→success: [15, 44]

## 전체 표

 episode label_name  loo_pred  loo_correct  cv5_pred  cv5_correct  loo_prob
       1       fail         0            1         0            1  0.016755
       2    success         0            0         0            0  0.075228
       3       fail         0            1         0            1  0.120069
       4       fail         0            1         0            1  0.009414
       5       fail         0            1         0            1  0.276737
       6       fail         0            1         0            1  0.016137
       7       fail         0            1         0            1  0.000813
       8       fail         0            1         0            1  0.146153
       9    success         1            1         1            1  0.886005
      10       fail         0            1         0            1  0.012812
      11       fail         0            1         0            1  0.413641
      12       fail         0            1         0            1  0.380281
      13       fail         0            1         1            0  0.432609
      14    success         1            1         1            1  0.595256
      15       fail         1            0         1            0  0.775220
      16    success         1            1         1            1  0.875036
      17    success         1            1         1            1  0.966926
      18       fail         0            1         0            1  0.026630
      19       fail         0            1         0            1  0.446698
      20    success         1            1         1            1  0.568369
      21       fail         0            1         0            1  0.170447
      22    success         1            1         1            1  0.963686
      23    success         1            1         1            1  0.804538
      24    success         0            0         0            0  0.123145
      25       fail         0            1         0            1  0.200687
      26    success         1            1         1            1  0.899021
      27    success         1            1         1            1  0.898014
      28       fail         0            1         0            1  0.143432
      29    success         1            1         1            1  0.998034
      30    success         1            1         1            1  0.636313
      31    success         1            1         1            1  0.994266
      32    success         1            1         1            1  0.881999
      33    success         1            1         1            1  0.589477
      34    success         0            0         0            0  0.249127
      35       fail         0            1         0            1  0.131469
      36    success         1            1         1            1  0.861354
      37    success         1            1         1            1  0.946368
      38    success         1            1         1            1  0.841467
      39    success         1            1         1            1  0.988085
      40    success         1            1         1            1  0.786726
      41    success         1            1         1            1  0.838311
      42    success         1            1         1            1  0.910828
      43    success         1            1         1            1  0.974235
      44       fail         1            0         1            0  0.762417
      45       fail         0            1         0            1  0.251654
      46    success         1            1         1            1  0.939705
      47    success         1            1         1            1  0.963793
      48       fail         0            1         0            1  0.238505