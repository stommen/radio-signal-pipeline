-- Estimate each cell's position from its measurements.
--
-- Every measurement knows its own position (lat, lon) and its offset from
-- the serving cell (dx_m east, dy_m north). So
--     cell_lat ~ lat - dy_m / (metres per degree latitude)
--     cell_lon ~ lon - dx_m / (metres per degree longitude at that latitude)
-- Averaging over all of a cell's measurements gives a robust estimate.
-- 111195 m/deg = 2*pi*6371 km / 360 (spherical Earth).
-- Rows with unknown offsets (NULL) are ignored by AVG automatically.

UPDATE cells
SET site_lat = (
        SELECT AVG(m.lat - m.dy_m / 111195.0)
        FROM measurements AS m
        WHERE m.cell_id = cells.cell_id),
    site_lon = (
        SELECT AVG(m.lon - m.dx_m / (111195.0 * cos(radians(m.lat))))
        FROM measurements AS m
        WHERE m.cell_id = cells.cell_id);
