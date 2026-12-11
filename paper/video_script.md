# Video script: Better Volatility Forecasts Improve Risk Targeting but Show No Clear Sharpe Gain

Lun Li. The same text is in each slide's speaker notes.
Total: 504 words, about 3.6 minutes at a relaxed pace (140 words a minute).

## Slide 1: Title  (~10 s)

Hi, I’m Lun Li. My project asks whether more accurate volatility forecasts make better portfolios, comparing GARCH, HAR and LSTM models on five ETFs.

## Slide 2: The question  (~23 s)

Daily returns are close to unpredictable: on the left, SPY returns show almost no autocorrelation. But the size of moves is predictable: squared returns stay correlated for weeks. So my question is whether a more accurate volatility forecast gives a better portfolio after costs, and whether its risk estimates hold up in stress.

## Slide 3: Data and methods  (~28 s)

I use daily prices for five ETFs from a frozen Yahoo snapshot. I train on 2005 to 2014, tune on 2015 to 2019, and test once on January 2020 to October 2026. Seven models forecast tomorrow’s variance, all trained on the same likelihood loss and refitted every year, using only past data. Each forecast drives a Value-at-Risk estimate and a volatility-targeted position with trading costs.

## Slide 4: Result 1: no model wins everywhere  (~18 s)

First, no model wins everywhere. The LSTM is best for SPY and international stocks, GJR for tech and gold, and HAR for bonds, and only two of these gains are significant against EWMA. Value-at-Risk is well calibrated except for long Treasuries.

## Slide 5: Result 2: accuracy goes with risk targeting, not Sharpe (descriptive)  (~34 s)

The key result. Each dot is one model on one asset, relative to EWMA. More accurate models track the volatility target better, with a rank correlation of 0.79. This is a descriptive summary: the 30 pairs share assets, models and test days, so they are not independent, and I don't treat it as a test. Accuracy shows no link to the after-cost Sharpe ratio, minus 0.09, and only two of thirty Sharpe differences are significant, about what chance would give.

## Slide 6: Result 3: the LSTM’s edge disappears under stress (exploratory)  (~33 s)

Results 3 and 4 are exploratory. I designed them after seeing the main test results, and they reuse the same test period, so they are not a fresh, independent confirmation. By market regime: in calm markets the LSTM and GJR gain the most, but under stress the LSTM is no better than EWMA, while plain GARCH and HAR hold up. The LSTM’s advantage in validation did not carry over to COVID and the 2022 rate shock.

## Slide 7: Result 4: a perfect forecast shows no clear Sharpe gain (exploratory)  (~32 s)

Is this just a short sample? I simulated 500 histories per asset from 2005 to 2014 data, where the true volatility is known. Even a perfect forecast shows no clear Sharpe gain over EWMA: the median gain is within plus or minus 0.007. But a test like mine would detect a gain only 2 to 9 percent of the time, so small gains can’t be ruled out. The real results look like typical draws.

## Slide 8: Takeaways and limitations  (~39 s)

To sum up: volatility is predictable, returns are not; no model wins everywhere; and better volatility forecasts improved risk targeting but showed no clear after-cost Sharpe gain, in this sample or in simulation. The main limitation is low power: small Sharpe gains can’t be ruled out. The regime and Monte Carlo results are exploratory and would need fresh data to confirm. Other limitations are the noisy volatility proxy, five ETFs and one test period, a zero cash rate, and a Monte Carlo that assumes a constant expected return. Thanks for watching.
