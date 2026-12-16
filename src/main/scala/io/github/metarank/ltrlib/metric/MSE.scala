package io.github.metarank.ltrlib.metric

import io.github.metarank.cfor._

object MSE extends Metric {
  def eval(y: Array[Array[Double]], yhat: Array[Array[Double]]): Double = {
    var sum = 0.0
    var cnt = 0
    cfor(0 until y.length) { i =>
      cfor(0 until y(i).length) { j =>
        {
          sum += (y(i)(j) - yhat(i)(j)) * (y(i)(j) - yhat(i)(j))
          cnt += 1
        }
      }

    }
    sum / cnt
  }
}
