## 1. The visit
I'd go with S07 for a technician visit. The maintenance log for 26th March 2025 notes that the old anemometer cups on S07 were cracked and have been replaced with a different brand of instrument. Post replacement there were a number of readings on S07 that were well below 3-3.5km/h. When I looked at the readings on S05, S06 and S08 at the same times they were all considerably higher. That would point to a calibration or scale issue. I'd have a technician look at the anemometer and confirm its calibration before applying any correction factor.

- The drop is on 26 March at approximately 15:40 UTC and S07 is then reading at about 0.3 of what its neighbours are reading.
- First check that the cups spin freely (even in very light wind). Then compare the sensor with a good hand held wind meter.
- Not S06: its clock is 6 hours behind after 24th March which I can deal with from the data by adding 6 hours. The S07 problem is not fixable without actually going to the sensor.

## 2. My least certain call
My least certain call is to correct the S07 wind speed by multiplying the readings by 3.26 after 26th March 2025. The basis for that is the continuing drop in wind speed after the anemometer was replaced with a different brand instrument (as per the maintenance log). S06 and S08 also recorded higher wind speeds at the same timestamps. Local wind conditions will of course vary between the stations and the exact correction factor has not been independently confirmed.

- For: the drop kicks in right at the swap and stays low, it's quite steady (around 0.26 to 0.36 times the neighbours).
- Against: the ratio isn't the same at every wind speed so one factor won't apply in all cases. 
A side-by-side test of the new sensor against a trusted wind meter in the same wind can be used to compare and verify it.

3.26 is the ratio the checker measured, averaging it another way came around 3.3-3.5.

## 3. Where the AI was wrong
- The AI checker tagged the temperature drops at four sites (S01, S02, S04, S06) on the 19th March as a "cold front passage". When I looked at the code it had written the window in by hand: wide_temp.loc["2025-03-19 06:00":"2025-03-19 18:00"]. So it was only ever going to find a front on that one day and only in temperature. I asked it to rework the logic so that it will work on all channels and all dates.
- The AI had S07's change in at 18:50 on 26 March. I went and looked at S07.csv and the wind goes from 2.3 at 15:30 to 0.3 at 15:40 and stays at 0.3, S03 and S05 are still around 2-3. So the AI was about 3 hours late. 

## 4. Next year
At 500 stations I wouldn't be comparing every station against every other station. I'd be comparing each station only against a handful of nearby stations of a similar height and climate and would be looking for a minimum number of good neighbours. If the neighbours disagreed I'd just flag it as "not sure" rather than "faulty". The first version I produced had 137 "keep" rows out of 150 so I'd be merging the multiple alerts for the same problem into a single one and sorting those by how serious they were and how sure I was of them. I wouldn't be automating the uncertain corrections such as the S07 wind factor or a pressure offset. Those would need to be confirmed by a person and every change would be logged.

## 5. By hand
S04 lon: 105.146
Earth rotates 360 degrees in 24 hours so that's 360/24 = 15 degrees per hour.
60/15 = 4 minutes per degree
So, 105.146 x 4 = 420.6 min = 7 hr 1 min

At 0 degrees longitude the sun is at 12:00.
Adding 7hr 1min to 12 PM: 12:00 + 7hr 1min = 19hr 1min

On 20th March the real sun is approximately 7 minutes behind a perfect clock so noon is 7 minutes late.
Therefore, 19hr 1min + 7min = 19hr 8min

The highest ghi_wm2 I got was 830 on 20th March at 19:40, roughly 32 minutes from the calculated time.

West of 0 degrees the sun is at its highest later than 12:00 so I add the time. The answer is approximately 19:08 UTC.
