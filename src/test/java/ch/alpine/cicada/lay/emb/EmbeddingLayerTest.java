// code by jph
package ch.alpine.cicada.lay.emb;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;

class EmbeddingLayerTest {
  @Test
  void test() {
    EmbeddingLayer embeddingLayer = new EmbeddingLayer(3, 4);
    NetLayers.initialize(embeddingLayer);
    Tensor y = embeddingLayer.forward(Tensors.vector(0, 1, 2, 1, 0));
    assertEquals(Dimensions.of(y), List.of(5, 4));
    embeddingLayer.back(y);
  }

  @Test
  void testScalar() {
    EmbeddingLayer embeddingLayer = new EmbeddingLayer(3, 4);
    NetLayers.initialize(embeddingLayer);
    Tensor y = embeddingLayer.forward(RealScalar.of(1));
    assertEquals(Dimensions.of(y), List.of(4));
    embeddingLayer.back(y);
  }

  @Test
  void testZero() {
    EmbeddingLayer embeddingLayer = new EmbeddingLayer(3, 4);
    NetLayers.initialize(embeddingLayer);
    Tensor y = embeddingLayer.forward(Tensors.vector(0, 2, 2, 2, 0));
    assertEquals(Dimensions.of(y), List.of(5, 4));
    Tensor back = embeddingLayer.back(y);
    assertTrue(Tensors.isEmpty(back));
  }

  @Test
  void testBatch() {
    EmbeddingLayer embeddingLayer = new EmbeddingLayer(3, 4);
    NetLayers.initialize(embeddingLayer);
    Tensor X = RandomVariate.of(DiscreteUniformDistribution.forArray(3), 10, 5);
    Tensor Y = embeddingLayer.forwardBatch(X);
    assertEquals(Dimensions.of(Y), List.of(10, 5, 4));
    Tensor back = embeddingLayer.backBatch(Y);
    assertEquals(back, ConstantArray.of(RealScalar.ONE, X.length(), 0));
  }
}
