# Video transcript: Better Volatility Forecasts Improve Risk Targeting but Show No Clear Sharpe Gain

Lun Li. Matches the speaker notes in `Li_Lun_Slides_Final.pptx` and the online deck.
Total: 630 words, about 4.5 minutes at a relaxed pace (140 words a minute); the limit is 5 minutes.

## Slide 1: Title  (~10 s)

Hi, I’m Lun Li. My project asks whether more accurate volatility forecasts make better portfolios, comparing GARCH, HAR and LSTM models on five ETFs.

## Slide 2: The question  (~33 s)

Daily stock returns are close to unpredictable. On the left, SPY’s returns from 2005 to 2014 show almost no autocorrelation. But the size of moves is predictable: on the right, squared returns stay correlated for weeks. That’s volatility clustering, and it makes volatility the natural forecasting target. So my question is: if a model forecasts volatility more accurately, does a portfolio that uses it do better after costs, and do its risk estimates hold up in stress?

## Slide 3: Data and methods  (~55 s)

I use daily adjusted prices for five ETFs: US large caps, tech, long Treasuries, gold and international stocks, downloaded once from Yahoo Finance and frozen. Training is 2005 to 2014, validation 2015 to 2019, and the test runs from January 2020 to October 2026, about seventeen hundred days, run exactly once. Seven models forecast tomorrow’s variance: two rolling windows, EWMA as the reference, GARCH, GJR-GARCH, a log-HAR regression and an LSTM. All the estimated models minimise the same likelihood loss and are refitted once a year. A forecast for day t only uses data up to the day before, and a self-test checks this by changing future data. Each forecast is used two ways: for Value-at-Risk, and to size a volatility-targeted position with five basis points of trading costs.

## Slide 4: Result 1: no model wins everywhere  (~34 s)

First result: no model wins everywhere. The LSTM is most accurate for SPY and international stocks, GJR for tech and gold, and HAR for bonds. Only two of these best-model gains are statistically significant against EWMA. The rolling windows are the least accurate everywhere, and GJR has the best average rank across assets. For risk estimates, the 1% Value-at-Risk is close to its target for every asset except long Treasuries, where losses broke through more often than they should.

## Slide 5: Result 2: accuracy goes with risk targeting, not Sharpe (descriptive)  (~34 s)

The key result. Each dot is one model on one asset, relative to EWMA. More accurate models track the volatility target better, with a rank correlation of 0.79. This is a descriptive summary: the 30 pairs share assets, models and test days, so they are not independent, and I don't treat it as a test. Accuracy shows no link to the after-cost Sharpe ratio, minus 0.09, and only two of thirty Sharpe differences are significant, about what chance would give.

## Slide 6: Result 3: the LSTM’s edge disappears under stress (exploratory)  (~33 s)

Results 3 and 4 are exploratory. I designed them after seeing the main test results, and they reuse the same test period, so they are not a fresh, independent confirmation. By market regime: in calm markets the LSTM and GJR gain the most, but under stress the LSTM is no better than EWMA, while plain GARCH and HAR hold up. The LSTM’s advantage in validation did not carry over to COVID and the 2022 rate shock.

## Slide 7: Result 4: a perfect forecast shows no clear Sharpe gain (exploratory)  (~32 s)

Is this just a short sample? I simulated 500 histories per asset from 2005 to 2014 data, where the true volatility is known. Even a perfect forecast shows no clear Sharpe gain over EWMA: the median gain is within plus or minus 0.007. But a test like mine would detect a gain only 2 to 9 percent of the time, so small gains can’t be ruled out. The real results look like typical draws.

## Slide 8: Takeaways and limitations  (~39 s)

To sum up: volatility is predictable, returns are not; no model wins everywhere; and better volatility forecasts improved risk targeting but showed no clear after-cost Sharpe gain, in this sample or in simulation. The main limitation is low power: small Sharpe gains can’t be ruled out. The regime and Monte Carlo results are exploratory and would need fresh data to confirm. Other limitations are the noisy volatility proxy, five ETFs and one test period, a zero cash rate, and a Monte Carlo that assumes a constant expected return. Thanks for watching.
