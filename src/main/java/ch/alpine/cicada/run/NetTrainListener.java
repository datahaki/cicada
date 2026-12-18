// code by jph
package ch.alpine.cicada.run;

@FunctionalInterface
public interface NetTrainListener {
  /** @param netTrain
   * @param epoch
   * @return whether to continue training */
  boolean epoch(NetTrain netTrain);
}
